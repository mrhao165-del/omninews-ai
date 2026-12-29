"""v4-onnx-01 supervised bilingual ONNX retention classifier (zero LLM calls, async-first).

Supports both exported bundle kinds via retention_calibration.json:
1. `bge_hybrid_mlp`: <2 MB 5-fold averaged ONNX over 1024-d BGE-M3 event_embedding + 28 causal
   and structural features (<1 ms CPU, fits inside 1024 MiB Modal hourly retention container).
2. `xlmr_int8` / `mdeberta_v3_int8`: Outlier-Aware Dynamic QInt8 transformer ONNX (~270 MB).

Design invariants:
- ZERO LLM calls during ingestion or hourly cron.
- All ONNX CPU inference runs off the asyncio event loop via `asyncio.to_thread`.
- Fails CLOSED to `pending_review` (protected from deletion) if the ONNX bundle is missing/corrupt.
- Enforces deterministic structural-shell bypass, near-copy bypass, non-promotion of standard
  verdicts via `bilingual_representative`, and max-5 cluster cap.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import threading
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

import numpy as np
import onnxruntime as ort
import structlog
from huggingface_hub import snapshot_download
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer

from src.core.config import Settings
from src.core.retention import ensure_utc
from src.nlp.enrichment import decode_embedding_bytes
from src.retention.representative import NEAR_COPY_COSINE, select_representatives
from src.retention.scoring import Candidate, Decision
from src.retention.single_source_v2 import (
    extract_canonical_material_numbers,
    normalize_publisher_id,
)

logger = structlog.get_logger(__name__)

V4_POLICY_PREFIX = "v4-onnx-"
V4_DEFAULT_POLICY_VERSION = "v4-onnx-01"
V4_FEATURE_SCHEMA_VERSION = "v4-feat-28-r1"
V4_NUM_FEATURES = 28

_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*%?")
_LARGE_METRIC_RE = re.compile(
    r"(?i)(?:\d+(?:[.,]\d+)?\s*(?:%|tỷ|triệu|nghìn tỷ|billion|million|trillion|usd|vnd|eur|gbp|"
    r"gw|mw|bps|tb|gb|nm)\b|\$\s*\d+(?:[.,]\d+)?\s*(?:b|m|k|bn|mn|billion|million|trillion)?\b)"
)
_QUOTE_RE = re.compile(r'["“”\u201c\u201d][^"“”\n]{12,240}["“”\u201c\u201d]')
_FORMAL_DOC_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:nghị định|thông tư|quyết định|nghị quyết|luật|dự thảo luật|chỉ thị)\s+(?:số\s+)?\d*|"
    r"arxiv:\s*\d{4}\.\d{4,5}|cve-\d{4}-\d{4,7}|"
    r"(?:sec\s+)?(?:form\s+|nt\s+)?(?:10-k|10-q|8-k|s-1)\b|"
    r"sec\s+filing|court\s+filing|antitrust\s+(?:lawsuit|ruling|order)|"
    r"(?:senate|house|congressional)\s+(?:hearing|committee|subpoena|transcript|testimony)|"
    r"executive\s+order|digital\s+(?:services|markets)\s+act|ai\s+act|rfc\s+\d{3,5}|"
    r"post-quantum|ml-kem|pqc"
    r")\b"
)
_REGULATORY_GOV_RE = re.compile(
    r"(?i)\b(?:"
    r"ngân hàng nhà nước|bộ tài chính|bộ công thương|bộ thông tin|bộ khoa học|bộ xây dựng|"
    r"bộ ngoại giao|cục hải quan|cục thống kê|tổng cục thống kê|ủy ban chứng khoán|"
    r"chính phủ|thủ tướng|quốc hội|european commission|federal reserve|sec|fcc|ftc|cma|doj|"
    r"cisa|nsa|nist|supreme court|world bank|imf|oecd|csis|iiss|iea|ubs|moody'?s|s&p|fitch"
    r")\b"
)
_SCIENTIFIC_RE = re.compile(
    r"(?i)\b(?:"
    r"in this paper|this work presents|we propose|we prove|theorem\s+\d+|ablation study|"
    r"benchmark|dataset|state-of-the-art|neural network|transformer|outperforms|"
    r"polynomial-time|github\.io|arxiv\.org|công trình nghiên cứu|tạp chí khoa học|"
    r"nhóm nghiên cứu|thử nghiệm lâm sàng|thuật toán"
    r")\b"
)
_WIRE_REPOST_RE = re.compile(
    r"(?:(?:^|[\s(\[—–-])(?:theo|nguồn|dẫn nguồn|tổng hợp từ|according to|via)\s*:?\s*"
    r"(?:bloomberg|reuters|financial times|ft|wall street journal|wsj|afp|ap|cnbc|"
    r"associated press|space|nasa|guardian|techcrunch|the verge|macrumors)\b|"
    r"\((?:reuters|ap|afp|bloomberg)\)\s*[-—–:]|"
    r"^\s*[A-ZĐÀ-Ỹ][\wĐđÀ-ỹ.\s]{1,35}\s+(?:tổng hợp|biên dịch)\s*$)",
    re.IGNORECASE | re.MULTILINE,
)
_EPHEMERAL_PRICE_RE = re.compile(
    r"(?i)\b(?:"
    r"giá vàng hôm nay|bảng giá vàng|tỷ giá trung tâm|tỷ giá ngoại tệ|vn-index|khối ngoại|"
    r"shares (?:jump|surge|rise|fall|drop|climb) \d|closing above \$|"
    r"dự báo thời tiết|kết quả xổ số|lịch thi đấu|lịch phát sóng"
    r")\b"
)
_PROMO_PR_RE = re.compile(
    r"(?i)\b(?:"
    r"thông cáo báo chí|bài viết tài trợ|tin tài trợ|sponsored content|advertorial|"
    r"cách tạo|hướng dẫn cách|mở hộp|quản trị công ty theo chuẩn|khánh thành nhà máy|"
    r"làm phó tổng giám đốc|bổ nhiệm|miễn nhiệm|sáp nhập công ty con|giải thưởng"
    r")\b"
)
_INTERACTIVE_PREFIX_RE = re.compile(r"^\s*\[interactive\]", re.IGNORECASE)
_LIVE_STUB_TITLE_RE = re.compile(r"\blive\s*:", re.IGNORECASE)
_REP_STAGE_TAGS: frozenset[str] = frozenset(
    {
        "score_threshold",
        "below_threshold",
        "bilingual_representative",
        "archive_cap",
        "near_duplicate",
        "repost_blocked",
    }
)


class OnnxRetentionCalibration(BaseModel):
    """Runtime calibration contract stored in retention_calibration.json beside the ONNX file."""

    model_config = ConfigDict(extra="ignore")

    policy_version: str = Field(default=V4_DEFAULT_POLICY_VERSION)
    model_kind: Literal["bge_hybrid_mlp", "xlmr_int8", "mdeberta_v3_int8"]
    backbone_name: str = Field(default="unknown")
    feature_schema_version: str = Field(default=V4_FEATURE_SCHEMA_VERSION)
    num_features: int = Field(default=V4_NUM_FEATURES, ge=1)
    max_length: int = Field(default=512, ge=64, le=1024)
    temperature: float = Field(default=1.0, gt=0.05)
    p_keep_threshold: float = Field(default=0.50, ge=0.10, le=0.95)
    p_high_value_threshold: float = Field(default=0.50, ge=0.10, le=0.95)
    onnx_filename: str = Field(default="model.onnx")
    onnx_sha256: str = Field(default="")


def is_v4_onnx_policy(policy_version: str) -> bool:
    """Return True when the active policy uses the supervised v4 ONNX retention classifier."""
    return policy_version.strip().startswith(V4_POLICY_PREFIX)


def _decode_unit_vec(raw: bytes | None) -> NDArray[np.float32] | None:
    if not raw or len(raw) != 4096:
        return None
    vec: NDArray[np.float32] = decode_embedding_bytes(raw)
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm == 0.0:
        return None
    return (vec / norm).astype(np.float32)


def extract_v4_features(
    *,
    lang: str,
    title: str,
    lead_excerpt: str | None,
    clean_content: str,
    entities_count: int,
    cluster_size_causal: int,
    distinct_publishers_causal: int,
    is_earliest_in_cluster: bool,
    has_earlier_peer: bool,
    max_earlier_peer_cos: float,
    max_same_lang_earlier_cos: float,
    max_peer_body_chars: int,
    has_cross_lingual_peer: bool,
) -> NDArray[np.float32]:
    """Compute the exact 28-element float32 vector mirrored from packages/nlp_training."""
    norm_title = unicodedata.normalize("NFC", title or "").strip()
    norm_lead = unicodedata.normalize("NFC", lead_excerpt or "").strip()
    norm_body = unicodedata.normalize("NFC", clean_content or "").strip()
    full_text = f"{norm_title}\n{norm_lead}\n{norm_body}"

    body_chars = len(norm_body)
    words = norm_body.split()
    word_count = len(words)
    paragraphs = [p for p in re.split(r"\n+", norm_body) if p.strip()]
    para_count = max(1, len(paragraphs))
    avg_para_words_scaled = min(3.0, (word_count / para_count) / 100.0)

    num_count = len(_NUMBER_RE.findall(full_text))
    large_metric_count = len(_LARGE_METRIC_RE.findall(full_text))
    quote_count = len(_QUOTE_RE.findall(norm_body))
    head_tail = f"{norm_title}\n{norm_lead}\n{norm_body[:450]}\n{norm_body[-250:]}"
    is_shell = bool(
        _INTERACTIVE_PREFIX_RE.search(norm_title)
        or (_LIVE_STUB_TITLE_RE.search(norm_title) and body_chars < 650)
    )
    len_ratio = (
        1.0
        if cluster_size_causal <= 1 or max_peer_body_chars <= 0
        else min(3.0, body_chars / float(max_peer_body_chars))
    )

    return np.array(
        [
            1.0 if lang == "vi" else 0.0,
            1.0 if lang == "en" else 0.0,
            math.log1p(body_chars),
            math.log1p(word_count),
            math.log1p(para_count),
            math.log1p(len(norm_title)),
            1.0 if norm_lead else 0.0,
            avg_para_words_scaled,
            math.log1p(num_count),
            math.log1p(large_metric_count),
            math.log1p(quote_count),
            1.0 if _FORMAL_DOC_RE.search(full_text) else 0.0,
            1.0 if _REGULATORY_GOV_RE.search(full_text) else 0.0,
            1.0 if _SCIENTIFIC_RE.search(full_text) else 0.0,
            1.0 if _WIRE_REPOST_RE.search(head_tail) else 0.0,
            1.0 if _EPHEMERAL_PRICE_RE.search(head_tail) else 0.0,
            1.0 if _PROMO_PR_RE.search(head_tail) else 0.0,
            1.0 if is_shell else 0.0,
            math.log1p(max(0, entities_count)),
            math.log1p(max(1, cluster_size_causal)),
            math.log1p(max(1, distinct_publishers_causal)),
            1.0 if cluster_size_causal <= 1 else 0.0,
            1.0 if is_earliest_in_cluster else 0.0,
            1.0 if has_earlier_peer else 0.0,
            float(max(0.0, min(1.0, max_earlier_peer_cos))),
            float(max(0.0, min(1.0, max_same_lang_earlier_cos))),
            float(len_ratio),
            1.0 if has_cross_lingual_peer else 0.0,
        ],
        dtype=np.float32,
    )


def format_v4_transformer_text(
    *,
    lang: str,
    title: str,
    lead_excerpt: str | None,
    clean_content: str,
    cluster_size_causal: int,
    max_earlier_peer_cos: float,
    has_earlier_peer: bool,
) -> str:
    """Format head+tail text matching packages/nlp_training/src/retention_features.py 1:1."""
    norm_title = unicodedata.normalize("NFC", title or "").strip()
    norm_lead = unicodedata.normalize("NFC", lead_excerpt or "").strip()
    norm_body = unicodedata.normalize("NFC", clean_content or "").strip()
    head_tail = f"{norm_title}\n{norm_lead}\n{norm_body[:450]}\n{norm_body[-250:]}"
    wire_flag = 1 if _WIRE_REPOST_RE.search(head_tail) else 0

    body_snippet = norm_body
    if len(body_snippet) > 2200:
        body_snippet = f"{body_snippet[:1650]}\n...\n{body_snippet[-550:]}"

    header = (
        f"[LANG={lang}] [CLUSTER={cluster_size_causal}] "
        f"[EARLIER={int(has_earlier_peer)}] [COS={max_earlier_peer_cos:.2f}] "
        f"[WIRE={wire_flag}] [CHARS={len(norm_body)}]"
    )
    parts = [header, norm_title]
    if norm_lead and norm_lead[:50].lower() not in norm_body[:120].lower():
        parts.append(norm_lead)
    parts.append(body_snippet)
    return "\n".join(p for p in parts if p)


def _softmax(logits: NDArray[np.float32]) -> NDArray[np.float32]:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float32)


def _is_structural_shell(item: Candidate) -> str | None:
    title = (item.title or "").strip()
    body_len = len((item.clean_content or "").strip())
    if _INTERACTIVE_PREFIX_RE.search(title):
        return "interactive_shell"
    if _LIVE_STUB_TITLE_RE.search(title) and body_len < 650:
        return "live_stub_shell"
    return None


def _is_near_copy(
    item: Candidate,
    prior_items: list[Candidate],
    vectors: dict[UUID, NDArray[np.float32]],
) -> bool:
    copies = [
        old
        for old in prior_items
        if old.lang == item.lang
        and round(float(vectors[item.id] @ vectors[old.id]), 6) >= NEAR_COPY_COSINE
    ]
    if not copies:
        return False
    known_entities = {e for old in copies for e in old.entities}
    known_numbers = {
        n
        for old in copies
        for n in extract_canonical_material_numbers(old.title, old.lead_excerpt, old.clean_content)
    }
    item_numbers = extract_canonical_material_numbers(
        item.title, item.lead_excerpt, item.clean_content
    )
    return not (item.entities - known_entities or item_numbers - known_numbers)


class OnnxRetentionRuntime:
    """Thread-safe lazy ONNX Runtime loader for v4-onnx-01 (BGE Hybrid or QInt8 Transformer)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._session: ort.InferenceSession | None = None
        self._tokenizer: Tokenizer | None = None
        self._cal: OnnxRetentionCalibration | None = None

    def _resolve_bundle_dir(self) -> Path:
        local_dir = Path(self.settings.news_retention_onnx_model_dir)
        if (local_dir / "retention_calibration.json").is_file():
            return local_dir
        repo = self.settings.news_retention_onnx_hf_repo.strip()
        if repo:
            rev = self.settings.news_retention_onnx_revision.strip() or None
            return Path(snapshot_download(repo_id=repo, revision=rev))
        raise FileNotFoundError(
            f"Retention ONNX calibration missing in {local_dir} and no HF repo configured"
        )

    def ensure_loaded(self) -> tuple[ort.InferenceSession, OnnxRetentionCalibration]:
        if self._session is not None and self._cal is not None:
            return self._session, self._cal
        with self._lock:
            if self._session is not None and self._cal is not None:
                return self._session, self._cal
            bdir = self._resolve_bundle_dir()
            cal = OnnxRetentionCalibration.model_validate_json(
                (bdir / "retention_calibration.json").read_text(encoding="utf-8")
            )
            onnx_path = bdir / cal.onnx_filename
            if not onnx_path.is_file():
                raise FileNotFoundError(f"ONNX weights missing: {onnx_path}")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, int(self.settings.nlp_intra_op_threads))
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.log_severity_level = 3
            sess = ort.InferenceSession(
                str(onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            if cal.model_kind != "bge_hybrid_mlp":
                tok_path = bdir / "tokenizer.json"
                if not tok_path.is_file():
                    raise FileNotFoundError(f"Tokenizer missing for transformer ONNX: {tok_path}")
                tok = Tokenizer.from_file(str(tok_path))
                tok.no_padding()
                tok.enable_truncation(max_length=cal.max_length)
                self._tokenizer = tok
            self._session = sess
            self._cal = cal
            return sess, cal

    def predict_probs_sync(
        self,
        *,
        embedding: NDArray[np.float32],
        features: NDArray[np.float32],
        transformer_text: str,
    ) -> tuple[NDArray[np.float32], OnnxRetentionCalibration]:
        sess, cal = self.ensure_loaded()
        if cal.model_kind == "bge_hybrid_mlp":
            out_p = sess.run(
                ["probs"],
                {
                    "embedding": embedding.reshape(1, -1).astype(np.float32),
                    "features": features.reshape(1, -1).astype(np.float32),
                },
            )[0]
            return out_p[0].astype(np.float32), cal
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer not initialized for transformer retention ONNX")
        enc = self._tokenizer.encode(transformer_text)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.ones_like(ids, dtype=np.int64)
        logits = sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
        return _softmax(logits.astype(np.float32))[0], cal


_RUNTIME_CACHE_LOCK = threading.Lock()
_RUNTIME_CACHE: dict[tuple[str, str, str], OnnxRetentionRuntime] = {}


def get_onnx_retention_runtime(settings: Settings) -> OnnxRetentionRuntime:
    key = (
        str(settings.news_retention_onnx_model_dir),
        str(settings.news_retention_onnx_hf_repo),
        str(settings.news_retention_onnx_revision),
    )
    with _RUNTIME_CACHE_LOCK:
        rt = _RUNTIME_CACHE.get(key)
        if rt is None:
            rt = OnnxRetentionRuntime(settings)
            _RUNTIME_CACHE[key] = rt
        return rt


def read_onnx_v4_model_kind(settings: Settings) -> str | None:
    """Read exported model_kind from retention_calibration.json without loading ONNX weights."""
    cal_file = Path(settings.news_retention_onnx_model_dir) / "retention_calibration.json"
    if not cal_file.is_file():
        return None
    try:
        raw = json.loads(cal_file.read_text(encoding="utf-8"))
        kind = raw.get("model_kind")
        return str(kind) if isinstance(kind, str) and kind else None
    except Exception:
        return None


def read_onnx_v4_metadata_hash(settings: Settings) -> str:
    """Read calibration fingerprint for compute_policy_config_hash without loading weights.

    When ``news_retention_onnx_hf_repo`` is set, return a canonical HF repo+revision identity so
    local CLI, Modal 8GB ingest, and Modal 1GB cron containers always emit identical config hashes.
    """
    repo = settings.news_retention_onnx_hf_repo.strip()
    if repo:
        rev = settings.news_retention_onnx_revision.strip() or "main"
        return f"hf:{repo}@{rev}"
    cal_file = Path(settings.news_retention_onnx_model_dir) / "retention_calibration.json"
    if not cal_file.is_file():
        return "unloaded:"
    try:
        raw = json.loads(cal_file.read_text(encoding="utf-8"))
        return (
            f"{raw.get('model_kind', '')}:{str(raw.get('onnx_sha256', ''))[:16]}:"
            f"{raw.get('p_keep_threshold', '')}:{raw.get('p_high_value_threshold', '')}"
        )
    except Exception:
        return "invalid_calibration"


def probs_to_v4_decision(
    probs: NDArray[np.float32],
    *,
    cal: OnnxRetentionCalibration,
    published_at: datetime,
    settings: Settings,
) -> tuple[Decision, bool]:
    """Convert calibrated 3-class ONNX probabilities into a validated archival Decision."""
    days = {
        "standard": settings.news_retention_days,
        "important": settings.news_important_retention_days,
        "high_value": settings.news_high_value_retention_days,
    }
    p_std, p_imp, p_hv = float(probs[0]), float(probs[1]), float(probs[2])
    p_keep = p_imp + p_hv

    tier: Literal["standard", "important", "high_value"]
    blocked = False
    if p_hv >= cal.p_high_value_threshold:
        tier = "high_value"
        score = int(round(80 + 20 * min(1.0, max(0.0, p_hv))))
    elif p_keep >= cal.p_keep_threshold:
        tier = "important"
        score = int(round(60 + 19 * min(1.0, max(0.0, p_keep))))
    else:
        tier = "standard"
        blocked = True
        score = int(round(59 * min(1.0, max(0.0, p_keep))))

    score = max(0, min(100, score))
    imp_pts = int(round(score * (p_imp / max(1e-6, p_keep)))) if tier != "standard" else 0
    hv_pts = max(0, score - imp_pts) if tier != "standard" else 0
    breakdown = (
        {"onnx_important_signal": imp_pts, "onnx_high_value_signal": hv_pts}
        if tier != "standard"
        else {"onnx_standard_signal": score}
    )
    reasons = [
        f"onnx_v4:{cal.model_kind}",
        f"onnx_tier:{tier}",
        f"probs:std={p_std:.3f},imp={p_imp:.3f},hv={p_hv:.3f}",
    ]
    pub_utc = ensure_utc(published_at)
    return (
        Decision(
            importance_score=score,
            retention_tier=tier,
            score_breakdown=breakdown,
            decision_reasons=reasons,
            retain_until=pub_utc + timedelta(days=days[tier]),
            is_cluster_representative=tier != "standard",
        ),
        blocked,
    )


async def score_cluster_onnx_v4(
    items: list[Candidate],
    settings: Settings,
    *,
    runtime: OnnxRetentionRuntime | None = None,
    cached_decisions: dict[UUID, Decision] | None = None,
    allow_inference: bool = True,
) -> tuple[dict[UUID, Decision], dict[UUID, dict[str, Any]]]:
    """Score a cluster using v4-onnx-01 (async-first via asyncio.to_thread, fail-closed)."""
    ordered = sorted(items, key=lambda c: (ensure_utc(c.published_at), c.id))
    cached = cached_decisions or {}
    days = {
        "standard": settings.news_retention_days,
        "important": settings.news_important_retention_days,
        "high_value": settings.news_high_value_retention_days,
    }

    results: dict[UUID, Decision] = {}
    diagnostics: dict[UUID, dict[str, Any]] = {}
    valid: list[Candidate] = []
    vectors: dict[UUID, NDArray[np.float32]] = {}
    groups: dict[UUID, str] = {}

    for item in ordered:
        if not item.clustering_verified:
            results[item.id] = Decision(
                None, "pending_review", {}, ["unclustered_or_incomplete_nlp"], None, False
            )
            diagnostics[item.id] = {"winning_scale": "pending_review"}
            continue
        vec = _decode_unit_vec(item.event_embedding)
        if not (
            item.title
            and item.title.strip()
            and item.source_slug
            and item.source_slug.strip()
            and item.published_at
            and item.lang in {"vi", "en"}
            and item.clean_content
            and item.clean_content.strip()
            and vec is not None
        ):
            reason = "missing_or_invalid_embedding" if vec is None else "missing_metadata"
            results[item.id] = Decision(None, "pending_review", {}, [reason], None, False)
            diagnostics[item.id] = {"winning_scale": "pending_review", "data_status": reason}
            continue
        valid.append(item)
        vectors[item.id] = vec
        groups[item.id] = normalize_publisher_id(item.source_slug)

    if not valid:
        return results, diagnostics

    rt = runtime if runtime is not None else get_onnx_retention_runtime(settings)
    eligible_for_rep: list[Candidate] = []
    pre_rep_tiers: dict[UUID, str] = {}
    scores_map: dict[UUID, int] = {}
    breakdowns_map: dict[UUID, dict[str, int]] = {}
    base_reasons_map: dict[UUID, list[str]] = {}
    blocked_promotion_ids: set[UUID] = set()

    for idx, item in enumerate(valid):
        prior = valid[:idx]
        if item.id in cached:
            prev = cached[item.id]
            clean_reasons = [
                r
                for r in prev.decision_reasons
                if r not in _REP_STAGE_TAGS and not r.startswith("pre_rep_tier:")
            ]
            if prev.retention_tier == "pending_review" or prev.importance_score is None:
                results[item.id] = prev
                continue
            eligible_for_rep.append(item)
            pre_rep_tiers[item.id] = prev.retention_tier
            scores_map[item.id] = prev.importance_score
            breakdowns_map[item.id] = dict(prev.score_breakdown)
            base_reasons_map[item.id] = clean_reasons
            if prev.retention_tier == "standard":
                blocked_promotion_ids.add(item.id)
            continue

        shell_kind = _is_structural_shell(item)
        if shell_kind is not None:
            eligible_for_rep.append(item)
            pre_rep_tiers[item.id] = "standard"
            scores_map[item.id] = 10
            breakdowns_map[item.id] = {"onnx_standard_signal": 10}
            base_reasons_map[item.id] = [f"onnx_v4:deterministic_{shell_kind}"]
            blocked_promotion_ids.add(item.id)
            continue

        if _is_near_copy(item, prior, vectors):
            eligible_for_rep.append(item)
            pre_rep_tiers[item.id] = "standard"
            scores_map[item.id] = 10
            breakdowns_map[item.id] = {"onnx_standard_signal": 10}
            base_reasons_map[item.id] = ["onnx_v4:deterministic_near_copy", "near_duplicate"]
            blocked_promotion_ids.add(item.id)
            continue

        if not allow_inference:
            results[item.id] = Decision(
                None,
                "pending_review",
                {},
                ["onnx_v4_awaiting_initial_classification"],
                None,
                False,
            )
            diagnostics[item.id] = {"winning_scale": "pending_review"}
            continue

        item_pub = ensure_utc(item.published_at)
        cutoff = item_pub + timedelta(days=7)
        causal_members = [
            m for m in valid if m.id == item.id or ensure_utc(m.published_at) <= cutoff
        ]
        earlier = [
            m for m in causal_members if m.id != item.id and ensure_utc(m.published_at) < item_pub
        ]
        others = [m for m in causal_members if m.id != item.id]
        pubs = {groups[m.id] for m in causal_members}
        langs = {m.lang for m in causal_members}
        max_cos = max(
            (float(np.clip(float(vectors[item.id] @ vectors[p.id]), 0.0, 1.0)) for p in earlier),
            default=0.0,
        )
        max_same_cos = max(
            (
                float(np.clip(float(vectors[item.id] @ vectors[p.id]), 0.0, 1.0))
                for p in earlier
                if p.lang == item.lang
            ),
            default=0.0,
        )
        max_peer_chars = max((len(p.clean_content.strip()) for p in others), default=0)

        feats = extract_v4_features(
            lang=item.lang,
            title=item.title,
            lead_excerpt=item.lead_excerpt,
            clean_content=item.clean_content,
            entities_count=len(item.entities),
            cluster_size_causal=len(causal_members),
            distinct_publishers_causal=len(pubs),
            is_earliest_in_cluster=len(earlier) == 0,
            has_earlier_peer=len(earlier) > 0,
            max_earlier_peer_cos=max_cos,
            max_same_lang_earlier_cos=max_same_cos,
            max_peer_body_chars=max_peer_chars,
            has_cross_lingual_peer=("vi" in langs and "en" in langs),
        )
        txt = format_v4_transformer_text(
            lang=item.lang,
            title=item.title,
            lead_excerpt=item.lead_excerpt,
            clean_content=item.clean_content,
            cluster_size_causal=len(causal_members),
            max_earlier_peer_cos=max_cos,
            has_earlier_peer=len(earlier) > 0,
        )

        try:
            probs, cal = await asyncio.to_thread(
                rt.predict_probs_sync,
                embedding=vectors[item.id],
                features=feats,
                transformer_text=txt,
            )
            dec, blocked = probs_to_v4_decision(
                probs, cal=cal, published_at=item.published_at, settings=settings
            )
        except Exception as exc:
            logger.warning(
                "onnx_v4_classification_failed_closed",
                article_id=str(item.id),
                error_type=type(exc).__name__,
                error=str(exc)[:180],
            )
            results[item.id] = Decision(
                None,
                "pending_review",
                {},
                ["onnx_v4_model_unavailable", f"error:{type(exc).__name__}"],
                None,
                False,
            )
            diagnostics[item.id] = {"winning_scale": "pending_review"}
            continue

        eligible_for_rep.append(item)
        pre_rep_tiers[item.id] = dec.retention_tier
        scores_map[item.id] = dec.importance_score or 0
        breakdowns_map[item.id] = dict(dec.score_breakdown)
        base_reasons_map[item.id] = list(dec.decision_reasons)
        if blocked or dec.retention_tier == "standard":
            blocked_promotion_ids.add(item.id)

    reserved = sum(
        item.id in results and item.locked_tier in {"important", "high_value"} for item in items
    )
    selections = select_representatives(
        eligible_for_rep,
        groups,
        vectors,
        breakdowns_map,
        settings,
        reserved,
        precomputed_tiers=pre_rep_tiers,
        scores_override=scores_map,
        use_canonical_numbers=True,
        blocked_promotion_ids=blocked_promotion_ids,
    )

    for item in eligible_for_rep:
        final_tier, rep_reason = selections[item.id]
        pre_tier = pre_rep_tiers[item.id]
        final_reasons = [rep_reason, *base_reasons_map[item.id]]
        if pre_tier != final_tier:
            final_reasons.append(f"pre_rep_tier:{pre_tier}->post_rep_tier:{final_tier}")
        results[item.id] = Decision(
            importance_score=scores_map[item.id],
            retention_tier=final_tier,
            score_breakdown=breakdowns_map[item.id],
            decision_reasons=final_reasons,
            retain_until=ensure_utc(item.published_at) + timedelta(days=days[final_tier]),
            is_cluster_representative=final_tier != "standard",
        )
        diagnostics[item.id] = {
            "policy_version": settings.news_retention_policy_version,
            "winning_scale": "onnx_v4",
            "score": scores_map[item.id],
            "pre_rep_tier": pre_tier,
            "post_rep_tier": final_tier,
        }

    return results, diagnostics
