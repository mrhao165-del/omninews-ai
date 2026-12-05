import asyncio
import os
import re
import shutil
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Protocol

import numpy as np
import onnx
import onnxruntime as ort
import structlog
from huggingface_hub import hf_hub_download, snapshot_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from tokenizers import Tokenizer

from src.core.config import Settings, get_settings
from src.nlp.canonicalizer import EntityCanonicalizer
from src.nlp.chunker import SemanticNewsChunker
from src.nlp.schemas import (
    ArticleEnrichmentResult,
    EnrichedChunk,
    EntityType,
    ExtractedEntity,
    HybridVectorEmbedding,
    NLPModelStatus,
    NLPServiceHealth,
    RawEntitySpan,
    RerankItem,
    SentimentLabel,
    SentimentPrediction,
)

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
logger = structlog.get_logger(__name__)

_RESOURCES_DIR = Path(__file__).resolve().parent / "resources"
_SPARSE_LINEAR_NPZ = _RESOURCES_DIR / "bge_m3_sparse_linear.npz"

_SENTIMENT_ID2LABEL: dict[int, SentimentLabel] = {
    0: "negative",
    1: "neutral",
    2: "positive",
}

_GLINER_PROMPT_SPECS: tuple[tuple[tuple[str, ...], EntityType], ...] = (
    (("organization",), "organization"),
    (("person",), "person"),
    (("location",), "location"),
    (("product", "or", "technology"), "product_tech"),
    (("financial", "metric"), "financial_metric"),
)

_GLINER_WORD_RE = re.compile(r"\w+(?:[-_]\w+)*|\S", re.UNICODE)
_SENT_END_TOKENS: frozenset[str] = frozenset({".", "!", "?", "…", ";"})
_BGE_SPECIAL_IDS: frozenset[int] = frozenset({0, 1, 2, 3})


class NLPInferenceProtocol(Protocol):
    """Typed protocol allowing real ONNX inference or deterministic test doubles."""

    def predict_sentiment(
        self, title: str, content: str, lead_excerpt: str | None = None
    ) -> SentimentPrediction: ...

    def extract_entities(
        self, title: str, content: str, lead_excerpt: str | None = None
    ) -> list[ExtractedEntity]: ...

    def embed_texts(self, texts: list[str], batch_size: int = 8) -> list[HybridVectorEmbedding]: ...

    def rerank(
        self,
        query: str,
        passages: list[str],
        top_k: int | None = None,
        batch_size: int = 8,
    ) -> list[RerankItem]: ...

    def enrich_article(
        self,
        *,
        title: str,
        clean_content: str,
        lead_excerpt: str | None,
        source_name: str,
        lang: str,
        published_at: datetime,
    ) -> ArticleEnrichmentResult: ...

    async def enrich_article_async(
        self,
        *,
        title: str,
        clean_content: str,
        lead_excerpt: str | None,
        source_name: str,
        lang: str,
        published_at: datetime,
    ) -> ArticleEnrichmentResult: ...

    def health_snapshot(self) -> NLPServiceHealth: ...

    def close(self) -> None: ...


def _file_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = path.stat().st_size
    for suffix in (path.name + ".data", path.stem + ".onnx_data", "Constant_7_attr__value"):
        ext = path.with_name(suffix)
        if ext.exists():
            total += ext.stat().st_size
    return round(total / (1024 * 1024), 2)


def _load_stateless_tokenizer(tokenizer_json_path: Path) -> Tokenizer:
    """Load Rust Tokenizer once with padding/truncation disabled for lock-free thread safety."""
    tok: Tokenizer = Tokenizer.from_file(str(tokenizer_json_path))
    tok.no_padding()
    tok.no_truncation()
    return tok


def _create_ort_cpu_session(
    model_path: Path, intra_threads: int, allow_spinning: bool
) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, intra_threads)
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    opts.add_session_config_entry("session.intra_op.allow_spinning", "1" if allow_spinning else "0")
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _compose_headline_and_body(title: str, content: str, lead_excerpt: str | None) -> str:
    """Combine title, non-redundant lead, and body without duplicating opening sentences."""
    clean_title = unicodedata.normalize("NFC", title).strip()
    clean_body = unicodedata.normalize("NFC", content).strip()
    clean_lead = unicodedata.normalize("NFC", lead_excerpt or "").strip()

    parts: list[str] = []
    if clean_title:
        parts.append(clean_title)
    if clean_lead:
        lead_prefix = clean_lead[: min(60, len(clean_lead))].lower()
        if lead_prefix not in clean_title.lower() and not clean_body.lower().startswith(
            lead_prefix
        ):
            parts.append(clean_lead)
    if clean_body:
        parts.append(clean_body)

    return "\n\n".join(parts).strip()


def _snap_word_window_end(words: list[str], start_idx: int, max_words: int) -> int:
    """Snap window end to sentence-ending punctuation near max_words to avoid slicing names."""
    raw_end = min(len(words), start_idx + max_words)
    if raw_end >= len(words):
        return len(words)
    min_snap = start_idx + max(24, int(max_words * 0.72))
    for idx in range(raw_end - 1, min_snap - 1, -1):
        if words[idx] in _SENT_END_TOKENS:
            return idx + 1
    return raw_end


def _load_sparse_linear_npz() -> tuple[np.ndarray, np.ndarray]:
    """Load official BGE-M3 sparse_linear (W: [1, 1024], b: [1]) packaged with apps/api."""
    data = np.load(str(_SPARSE_LINEAR_NPZ))
    return np.asarray(data["weight"], dtype=np.float32), np.asarray(data["bias"], dtype=np.float32)


class NLPInferenceService:
    """Lifecycle-managed CPU ONNX Runtime service for Sentiment, GLiNER Multi-v2.1, and BGE-M3."""

    def __init__(
        self,
        settings: Settings | None = None,
        canonicalizer: EntityCanonicalizer | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.canonicalizer = canonicalizer or EntityCanonicalizer()
        self._init_lock = threading.RLock()
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=self.settings.nlp_worker_concurrency,
            thread_name_prefix="omninews-onnx",
        )
        self._closed = False

        self._sentiment_sess: ort.InferenceSession | None = None
        self._sentiment_tok: Tokenizer | None = None
        self._sentiment_path: Path | None = None

        self._gliner_sess: ort.InferenceSession | None = None
        self._gliner_tok: Tokenizer | None = None
        self._gliner_path: Path | None = None
        self._gliner_max_width: int = 12
        self._gliner_max_len: int = 384

        self._bge_sess: ort.InferenceSession | None = None
        self._bge_tok: Tokenizer | None = None
        self._bge_path: Path | None = None
        self._bge_has_fused_sparse: bool = True
        self._bge_sparse_w: np.ndarray | None = None
        self._bge_sparse_b: np.ndarray | None = None
        self._chunker: SemanticNewsChunker | None = None

        self._reranker_sess: ort.InferenceSession | None = None
        self._reranker_tok: Tokenizer | None = None
        self._reranker_path: Path | None = None

    def _get_executor(self) -> ThreadPoolExecutor:
        """Return active ThreadPoolExecutor, resurrecting safely if previously closed."""
        if self._executor is not None and not self._closed:
            return self._executor
        with self._init_lock:
            if self._executor is None or self._closed:
                self._executor = ThreadPoolExecutor(
                    max_workers=self.settings.nlp_worker_concurrency,
                    thread_name_prefix="omninews-onnx",
                )
                self._closed = False
            return self._executor

    @property
    def _allow_spinning(self) -> bool:
        # Disable thread spinning only on constrained <=2 vCPU cloud containers;
        # on multi-core hosts, disabling spinning triggers 15.6ms OS sleep quantum delays.
        return self.settings.nlp_intra_op_threads > 2 or self.settings.nlp_worker_concurrency <= 1

    def _resolve_sentiment_bundle(self) -> tuple[Path, Path]:
        local_dir = Path(self.settings.nlp_sentiment_model_dir)
        for cand in ("model_int8.onnx", "onnx/model_int8.onnx", "model.onnx"):
            mdl = local_dir / cand
            tok = local_dir / "tokenizer.json"
            if mdl.exists() and tok.exists():
                return mdl, tok

        # Download full repository snapshot so external data & calibration files stay intact
        snap = Path(snapshot_download(repo_id=self.settings.nlp_sentiment_hf_repo))
        tok_snap = snap / "tokenizer.json"
        for cand in ("model_int8.onnx", "onnx/model_int8.onnx", "model.onnx"):
            mdl_snap = snap / cand
            if mdl_snap.exists() and tok_snap.exists():
                return mdl_snap, tok_snap
        repo = self.settings.nlp_sentiment_hf_repo
        raise FileNotFoundError(f"Sentiment ONNX bundle missing in {local_dir} and {repo}")

    def _resolve_gliner_bundle(self) -> tuple[Path, Path]:
        """Resolve local Outlier-Aware QInt8 GLiNER, HF INT8 snapshot, or auto-build fallback."""
        local_dir = Path(self.settings.nlp_gliner_model_dir)
        int8_local = local_dir / "model_int8.onnx"
        tok_local = local_dir / "tokenizer.json"
        if int8_local.exists() and tok_local.exists():
            return int8_local, tok_local

        repo = self.settings.nlp_gliner_hf_repo
        try:
            snap = Path(
                snapshot_download(
                    repo_id=repo,
                    allow_patterns=[
                        "model_int8.onnx",
                        "onnx/model_int8.onnx",
                        "tokenizer.json",
                        "gliner_config.json",
                        "config.json",
                        "added_tokens.json",
                        "special_tokens_map.json",
                        "tokenizer_config.json",
                    ],
                )
            )
            tok_snap = snap / "tokenizer.json"
            for cand in ("model_int8.onnx", "onnx/model_int8.onnx"):
                mdl_snap = snap / cand
                if mdl_snap.exists() and tok_snap.exists():
                    return mdl_snap, tok_snap
        except Exception:  # noqa: S110
            pass

        # Auto-quantize Outlier-Aware QInt8 from upstream FP32 repo if pre-quantized unavailable
        local_dir.mkdir(parents=True, exist_ok=True)
        fp32_hub = hf_hub_download(repo_id=repo, filename="onnx/model.onnx")
        for fname in ("tokenizer.json", "gliner_config.json", "config.json"):
            try:
                src = hf_hub_download(repo_id=repo, filename=fname)
                shutil.copy2(src, local_dir / fname)
            except Exception:  # noqa: S110
                pass

        onnx_m = onnx.load(fp32_hub, load_external_data=True)
        inits = {i.name for i in onnx_m.graph.initializer}
        excl: list[str] = []
        for node in onnx_m.graph.node:
            nm = node.name or ""
            if node.op_type == "LSTM":
                excl.append(nm)
            elif node.op_type == "MatMul" and not (set(node.input) & inits):
                excl.append(nm)
            elif "span_rep_layer" in nm or "prompt_rep_layer" in nm or "rnn" in nm:
                excl.append(nm)
            elif node.op_type == "MatMul" and "output/dense" in nm and "attention" not in nm:
                excl.append(nm)

        step1_tmp = local_dir / "_gliner_step1.onnx"
        try:
            quantize_dynamic(
                model_input=fp32_hub,
                model_output=str(step1_tmp),
                op_types_to_quantize=["Gather"],
                per_channel=False,
                weight_type=QuantType.QInt8,
            )
            quantize_dynamic(
                model_input=str(step1_tmp),
                model_output=str(int8_local),
                op_types_to_quantize=["MatMul", "Gemm"],
                nodes_to_exclude=excl,
                per_channel=True,
                weight_type=QuantType.QInt8,
                extra_options={"MatMulConstBOnly": True},
            )
        finally:
            step1_tmp.unlink(missing_ok=True)

        return int8_local, tok_local

    def _resolve_bge_bundle(self) -> tuple[Path, Path]:
        """Resolve local fused BGE-M3 QInt8 or full HF snapshot including external .onnx_data."""
        local_dir = Path(self.settings.nlp_bge_m3_model_dir)
        for cand in ("model_int8.onnx", "onnx/model_int8.onnx", "onnx/model.onnx"):
            mdl = local_dir / cand
            tok = local_dir / "tokenizer.json"
            if mdl.exists() and tok.exists():
                return mdl, tok

        # Use snapshot_download so model.onnx_data and Constant_7_attr__value are co-located!
        snap = Path(
            snapshot_download(
                repo_id=self.settings.nlp_bge_m3_hf_repo,
                allow_patterns=[
                    "onnx/*",
                    "*.onnx",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "config.json",
                ],
            )
        )
        tok_snap = (
            snap / "tokenizer.json"
            if (snap / "tokenizer.json").exists()
            else snap / "onnx" / "tokenizer.json"
        )
        for cand in ("model_int8.onnx", "onnx/model_int8.onnx", "onnx/model.onnx"):
            mdl_snap = snap / cand
            if mdl_snap.exists() and tok_snap.exists():
                return mdl_snap, tok_snap
        raise FileNotFoundError(
            f"BGE-M3 ONNX bundle missing in {local_dir} and {self.settings.nlp_bge_m3_hf_repo}"
        )

    def _ensure_sentiment_loaded(self) -> tuple[ort.InferenceSession, Tokenizer]:
        if self._sentiment_sess is not None and self._sentiment_tok is not None:
            return self._sentiment_sess, self._sentiment_tok
        with self._init_lock:
            if self._sentiment_sess is None or self._sentiment_tok is None:
                mdl_path, tok_path = self._resolve_sentiment_bundle()
                self._sentiment_tok = _load_stateless_tokenizer(tok_path)
                sent_threads = self.settings.nlp_intra_op_threads
                self._sentiment_sess = _create_ort_cpu_session(
                    mdl_path, sent_threads, self._allow_spinning
                )
                self._sentiment_path = mdl_path
                logger.info(
                    "nlp_sentiment_loaded",
                    path=str(mdl_path),
                    size_mb=_file_size_mb(mdl_path),
                    threads=sent_threads,
                )
            return self._sentiment_sess, self._sentiment_tok

    def _ensure_gliner_loaded(self) -> tuple[ort.InferenceSession, Tokenizer]:
        if self._gliner_sess is not None and self._gliner_tok is not None:
            return self._gliner_sess, self._gliner_tok
        with self._init_lock:
            if self._gliner_sess is None or self._gliner_tok is None:
                mdl_path, tok_path = self._resolve_gliner_bundle()
                self._gliner_tok = _load_stateless_tokenizer(tok_path)
                self._gliner_sess = _create_ort_cpu_session(
                    mdl_path, self.settings.nlp_intra_op_threads, self._allow_spinning
                )
                self._gliner_path = mdl_path
                logger.info(
                    "nlp_gliner_loaded",
                    path=str(mdl_path),
                    size_mb=_file_size_mb(mdl_path),
                    threads=self.settings.nlp_intra_op_threads,
                )
            return self._gliner_sess, self._gliner_tok

    def _ensure_bge_loaded(self) -> tuple[ort.InferenceSession, Tokenizer, SemanticNewsChunker]:
        if self._bge_sess is not None and self._bge_tok is not None and self._chunker is not None:
            return self._bge_sess, self._bge_tok, self._chunker
        with self._init_lock:
            if self._bge_sess is None or self._bge_tok is None or self._chunker is None:
                mdl_path, tok_path = self._resolve_bge_bundle()
                bge_tok = _load_stateless_tokenizer(tok_path)
                bge_sess = _create_ort_cpu_session(
                    mdl_path, self.settings.nlp_intra_op_threads, self._allow_spinning
                )
                out_names = {o.name for o in bge_sess.get_outputs()}
                self._bge_has_fused_sparse = "sparse_weights" in out_names
                if not self._bge_has_fused_sparse:
                    self._bge_sparse_w, self._bge_sparse_b = _load_sparse_linear_npz()
                self._bge_tok = bge_tok
                self._bge_sess = bge_sess
                self._bge_path = mdl_path
                self._chunker = SemanticNewsChunker(
                    encode_fn=lambda txt: bge_tok.encode(txt, add_special_tokens=False).ids,
                    decode_fn=lambda ids: bge_tok.decode(ids, skip_special_tokens=True),
                    target_tokens=self.settings.nlp_chunk_target_tokens,
                    max_tokens=self.settings.nlp_chunk_max_tokens,
                    overlap_tokens=self.settings.nlp_chunk_overlap_tokens,
                    model_max_tokens=self.settings.nlp_bge_max_length,
                )
                logger.info(
                    "nlp_bge_m3_loaded",
                    path=str(mdl_path),
                    size_mb=_file_size_mb(mdl_path),
                    fused_sparse=self._bge_has_fused_sparse,
                )
            return self._bge_sess, self._bge_tok, self._chunker

    def _resolve_reranker_bundle(self) -> tuple[Path, Path]:
        """Resolve local Per-Channel QInt8 BGE-Reranker-v2-m3 or HF snapshot."""
        local_dir = Path(self.settings.nlp_reranker_model_dir)
        for cand in ("model_int8.onnx", "onnx/model_int8.onnx", "onnx/model.onnx", "model.onnx"):
            mdl = local_dir / cand
            tok = local_dir / "tokenizer.json"
            if mdl.exists() and tok.exists():
                return mdl, tok

        snap = Path(
            snapshot_download(
                repo_id=self.settings.nlp_reranker_hf_repo,
                allow_patterns=[
                    "onnx/*",
                    "*.onnx",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "config.json",
                ],
            )
        )
        tok_snap = (
            snap / "tokenizer.json"
            if (snap / "tokenizer.json").exists()
            else snap / "onnx" / "tokenizer.json"
        )
        for cand in ("model_int8.onnx", "onnx/model_int8.onnx", "onnx/model.onnx", "model.onnx"):
            mdl_snap = snap / cand
            if mdl_snap.exists() and tok_snap.exists():
                return mdl_snap, tok_snap
        repo = self.settings.nlp_reranker_hf_repo
        raise FileNotFoundError(f"Reranker ONNX bundle missing in {local_dir} and {repo}")

    def _ensure_reranker_loaded(self) -> tuple[ort.InferenceSession, Tokenizer]:
        if self._reranker_sess is not None and self._reranker_tok is not None:
            return self._reranker_sess, self._reranker_tok
        with self._init_lock:
            if self._reranker_sess is None or self._reranker_tok is None:
                mdl_path, tok_path = self._resolve_reranker_bundle()
                self._reranker_tok = _load_stateless_tokenizer(tok_path)
                self._reranker_sess = _create_ort_cpu_session(
                    mdl_path, self.settings.nlp_intra_op_threads, self._allow_spinning
                )
                self._reranker_path = mdl_path
                logger.info(
                    "nlp_reranker_loaded",
                    path=str(mdl_path),
                    size_mb=_file_size_mb(mdl_path),
                    threads=self.settings.nlp_intra_op_threads,
                )
            return self._reranker_sess, self._reranker_tok

    def warmup(self, include_reranker: bool = False) -> None:
        """Eagerly load and run 1 dummy forward pass on ONNX models."""
        self.predict_sentiment("OmniNews warmup", "Kiểm tra khởi động mô hình cảm xúc.")
        self.extract_entities("NVIDIA và FPT mở rộng hợp tác AI tại Việt Nam.", "")
        self.embed_texts(["OmniNews AI hybrid embedding warmup."])
        if include_reranker:
            self.rerank("Kiểm tra xếp hạng", ["OmniNews AI cross-lingual reranker warmup."])

    async def warmup_async(self, include_reranker: bool = False) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._get_executor(), self.warmup, include_reranker)

    @staticmethod
    def _truncate_xlmr_ids(ids: list[int], max_len: int) -> list[int]:
        if not ids:
            return [0, 2]
        if len(ids) <= max_len:
            return ids
        truncated = ids[: max_len - 1]
        truncated.append(2)
        return truncated

    def predict_sentiment(
        self, title: str, content: str, lead_excerpt: str | None = None
    ) -> SentimentPrediction:
        """Run calibrated 3-class sentiment classification up to max_length=384 tokens."""
        t0 = time.perf_counter()
        clean_title = unicodedata.normalize("NFC", title).strip()
        clean_lead = unicodedata.normalize("NFC", lead_excerpt or "").strip()
        clean_body = unicodedata.normalize("NFC", content).strip()

        # When an editorial Sapo/lead exists alongside a headline, classify Headline + Sapo
        # (+ opening clause if Sapo is short); for standalone text (lead=None), use up to 750 chars.
        if clean_title and len(clean_lead) >= 80:
            bounded_text = f"{clean_title}\n\n{clean_lead}"[:520]
        elif clean_title and clean_body:
            bounded_text = _compose_headline_and_body(clean_title, clean_body, clean_lead)[:520]
        else:
            bounded_text = (clean_body or clean_title)[:750]

        if not bounded_text:
            return SentimentPrediction(
                label="neutral",
                score=1.0,
                probabilities={"negative": 0.0, "neutral": 1.0, "positive": 0.0},
                latency_ms=0.0,
            )

        sess, tok = self._ensure_sentiment_loaded()
        raw_ids: list[int] = tok.encode(bounded_text, add_special_tokens=True).ids
        ids = self._truncate_xlmr_ids(raw_ids, self.settings.nlp_sentiment_max_length)

        input_ids = np.asarray([ids], dtype=np.int64)
        attention_mask = np.ones_like(input_ids, dtype=np.int64)
        logits = sess.run(
            ["logits"],
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )[0][0]

        logits_f64 = np.asarray(logits, dtype=np.float64)
        if not np.all(np.isfinite(logits_f64)):
            return SentimentPrediction(
                label="neutral",
                score=1.0,
                probabilities={"negative": 0.0, "neutral": 1.0, "positive": 0.0},
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        shifted = logits_f64 - np.max(logits_f64)
        exp_vals = np.exp(shifted)
        probs = exp_vals / np.sum(exp_vals)
        pred_idx = int(np.argmax(probs))
        label = _SENTIMENT_ID2LABEL[pred_idx]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return SentimentPrediction(
            label=label,
            score=round(float(probs[pred_idx]), 4),
            probabilities={
                "negative": round(float(probs[0]), 4),
                "neutral": round(float(probs[1]), 4),
                "positive": round(float(probs[2]), 4),
            },
            latency_ms=latency_ms,
        )

    async def predict_sentiment_async(
        self, title: str, content: str, lead_excerpt: str | None = None
    ) -> SentimentPrediction:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._get_executor(), self.predict_sentiment, title, content, lead_excerpt
        )

    def _run_gliner_window(
        self,
        sess: ort.InferenceSession,
        tok: Tokenizer,
        bounded_chars: str,
        window_matches: list[re.Match[str]],
    ) -> list[RawEntitySpan]:
        if not window_matches:
            return []

        raw_words = [m.group(0) for m in window_matches]
        char_offsets = [(m.start(), m.end()) for m in window_matches]

        prompt_tokens: list[str] = []
        class_types: list[EntityType] = []
        for label_words, canonical_type in _GLINER_PROMPT_SPECS:
            prompt_tokens.append("<<ENT>>")
            prompt_tokens.extend(label_words)
            class_types.append(canonical_type)
        prompt_tokens.append("<<SEP>>")
        prompt_word_count = len(prompt_tokens)

        full_seq = prompt_tokens + raw_words
        enc = tok.encode(full_seq, is_pretokenized=True, add_special_tokens=True)

        sep_id = tok.token_to_id("[SEP]") or 2
        max_subtokens = self._gliner_max_len

        input_ids: list[int] = []
        words_mask: list[int] = []
        kept_word_indices: list[int] = []
        orig_to_contiguous: dict[int, int] = {}

        for tok_id, word_id in zip(enc.ids, enc.word_ids, strict=True):
            if len(input_ids) >= max_subtokens - 1:
                break
            if word_id is None or word_id < prompt_word_count:
                if tok_id == sep_id and input_ids:
                    continue
                input_ids.append(tok_id)
                words_mask.append(0)
            else:
                orig_idx = word_id - prompt_word_count
                if orig_idx not in orig_to_contiguous:
                    contiguous_1based = len(orig_to_contiguous) + 1
                    orig_to_contiguous[orig_idx] = contiguous_1based
                    kept_word_indices.append(orig_idx)
                    words_mask.append(contiguous_1based)
                else:
                    words_mask.append(0)
                input_ids.append(tok_id)

        num_words = len(kept_word_indices)
        if num_words == 0:
            return []

        input_ids.append(sep_id)
        words_mask.append(0)

        max_width = self._gliner_max_width
        num_spans = num_words * max_width
        span_idx = np.zeros((1, num_spans, 2), dtype=np.int64)
        span_mask = np.zeros((1, num_spans), dtype=bool)
        cursor = 0
        for start_w in range(num_words):
            for width in range(max_width):
                end_w = start_w + width
                span_idx[0, cursor, 0] = start_w
                span_idx[0, cursor, 1] = end_w if end_w < num_words else 0
                if end_w < num_words:
                    span_mask[0, cursor] = True
                cursor += 1

        ort_inputs = {
            "input_ids": np.asarray([input_ids], dtype=np.int64),
            "attention_mask": np.ones((1, len(input_ids)), dtype=np.int64),
            "words_mask": np.asarray([words_mask], dtype=np.int64),
            "text_lengths": np.asarray([[num_words]], dtype=np.int64),
            "span_idx": span_idx,
            "span_mask": span_mask,
        }
        logits = sess.run(["logits"], ort_inputs)[0][0]
        clipped = np.clip(np.asarray(logits, dtype=np.float64), -50.0, 50.0)
        probs = 1.0 / (1.0 + np.exp(-clipped))

        threshold = self.settings.nlp_gliner_threshold
        raw_spans: list[RawEntitySpan] = []
        hit_coords = np.argwhere(probs >= threshold)
        for s_idx, w_idx, c_idx in hit_coords:
            s_i = int(s_idx)
            w_i = int(w_idx)
            c_i = int(c_idx)
            e_i = s_i + w_i
            if e_i >= num_words or c_i >= len(class_types):
                continue
            char_start = char_offsets[kept_word_indices[s_i]][0]
            char_end = char_offsets[kept_word_indices[e_i]][1]
            mention = bounded_chars[char_start:char_end]
            raw_spans.append(
                RawEntitySpan(
                    text=mention,
                    entity_type=class_types[c_i],
                    confidence=float(probs[s_i, w_i, c_i]),
                    char_start=char_start,
                    char_end=char_end,
                )
            )
        return raw_spans

    def extract_entities(
        self, title: str, content: str, lead_excerpt: str | None = None
    ) -> list[ExtractedEntity]:
        """Extract and canonicalize named entities via sentence-aligned GLiNER Multi-v2.1."""
        combined = _compose_headline_and_body(title, content, lead_excerpt)
        if not combined:
            return []

        bounded_chars = combined[:3500]
        if not any(ch.isalnum() for ch in bounded_chars):
            return []
        all_matches = list(_GLINER_WORD_RE.finditer(bounded_chars))
        if not all_matches:
            return []

        sess, tok = self._ensure_gliner_loaded()
        all_words = [m.group(0) for m in all_matches]
        end_w1 = _snap_word_window_end(all_words, 0, self.settings.nlp_gliner_max_words)
        spans_p1 = self._run_gliner_window(sess, tok, bounded_chars, all_matches[:end_w1])
        gaz_spans = self.canonicalizer.extract_gazetteer_matches(bounded_chars[:1000])
        return self.canonicalizer.deduplicate_and_canonicalize([*spans_p1, *gaz_spans])

    async def extract_entities_async(
        self, title: str, content: str, lead_excerpt: str | None = None
    ) -> list[ExtractedEntity]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._get_executor(), self.extract_entities, title, content, lead_excerpt
        )

    def embed_texts(self, texts: list[str], batch_size: int = 8) -> list[HybridVectorEmbedding]:
        """Generate 1024-d L2-normalized dense + official BGE-M3 ReLU sparse lexical vectors."""
        if not texts:
            return []

        sess, tok, _ = self._ensure_bge_loaded()
        max_len = self.settings.nlp_bge_max_length

        encoded_all: list[list[int]] = []
        for txt in texts:
            clean = unicodedata.normalize("NFC", txt).strip()
            if not clean:
                encoded_all.append([0, 2])
            else:
                ids = tok.encode(clean[:12000], add_special_tokens=True).ids
                encoded_all.append(self._truncate_xlmr_ids(ids, max_len))

        order = sorted(range(len(texts)), key=lambda i: len(encoded_all[i]))
        results: list[HybridVectorEmbedding | None] = [None] * len(texts)

        safe_batch = max(1, batch_size)
        for b_start in range(0, len(order), safe_batch):
            batch_indices = order[b_start : b_start + safe_batch]
            seqs = [encoded_all[i] for i in batch_indices]
            seq_max = max(len(s) for s in seqs)

            input_ids = np.ones((len(seqs), seq_max), dtype=np.int64)
            attention_mask = np.zeros((len(seqs), seq_max), dtype=np.int64)
            for row_i, s in enumerate(seqs):
                input_ids[row_i, : len(s)] = s
                attention_mask[row_i, : len(s)] = 1

            if self._bge_has_fused_sparse:
                dense_out, sparse_out = sess.run(
                    ["dense_vecs", "sparse_weights"],
                    {"input_ids": input_ids, "attention_mask": attention_mask},
                )
            else:
                tok_embs, sent_embs = sess.run(
                    ["token_embeddings", "sentence_embedding"],
                    {"input_ids": input_ids, "attention_mask": attention_mask},
                )
                dense_out = sent_embs
                # Apply exact official BGE-M3 sparse_linear head: ReLU(tok_embs @ W^T + b)
                sp_w = self._bge_sparse_w
                sp_b = self._bge_sparse_b
                if sp_w is None or sp_b is None:
                    sp_w, sp_b = _load_sparse_linear_npz()
                    self._bge_sparse_w, self._bge_sparse_b = sp_w, sp_b
                raw_sp = np.matmul(tok_embs, sp_w.T).squeeze(-1) + sp_b[0]
                sparse_out = np.maximum(0.0, raw_sp) * attention_mask

            for row_i, orig_idx in enumerate(batch_indices):
                vec = np.asarray(dense_out[row_i], dtype=np.float64)
                norm = float(np.linalg.norm(vec))
                if norm > 1e-12 and np.all(np.isfinite(vec)):
                    vec = vec / norm
                else:
                    vec = np.zeros(1024, dtype=np.float64)

                token_max: dict[int, float] = {}
                seq_ids = seqs[row_i]
                weights_row = sparse_out[row_i]
                for pos, tok_id in enumerate(seq_ids):
                    if tok_id in _BGE_SPECIAL_IDS or tok_id < 0:
                        continue
                    w = float(weights_row[pos])
                    if w > 1e-4 and np.isfinite(w):
                        prev = token_max.get(tok_id, 0.0)
                        if w > prev:
                            token_max[tok_id] = w

                sorted_keys = sorted(token_max.keys())
                sparse_vals = [round(token_max[k], 5) for k in sorted_keys]

                results[orig_idx] = HybridVectorEmbedding(
                    dense=[round(float(x), 6) for x in vec.tolist()],
                    sparse_indices=sorted_keys,
                    sparse_values=sparse_vals,
                )

        return [r for r in results if r is not None]

    async def embed_texts_async(
        self, texts: list[str], batch_size: int = 8
    ) -> list[HybridVectorEmbedding]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._get_executor(), self.embed_texts, texts, batch_size)

    def rerank(
        self,
        query: str,
        passages: list[str],
        top_k: int | None = None,
        batch_size: int = 8,
        max_length: int | None = None,
    ) -> list[RerankItem]:
        """Score (query, passage) pairs with bge-reranker-v2-m3 preserving full query tokens."""
        if not passages:
            return []
        clean_q = unicodedata.normalize("NFC", query).strip()
        if not clean_q:
            items = [RerankItem(index=i, score=0.0, text=p) for i, p in enumerate(passages)]
            return items[:top_k] if top_k is not None else items

        sess, tok = self._ensure_reranker_loaded()
        eff_max_len = (
            max_length if max_length is not None else self.settings.nlp_reranker_max_length
        )

        # XLM-RoBERTa pair template: <s> query_ids </s></s> passage_ids </s>
        max_q_tokens = min(160, max(24, eff_max_len // 2))
        q_ids: list[int] = tok.encode(clean_q[:2000], add_special_tokens=False).ids[:max_q_tokens]
        max_p_tokens = max(32, eff_max_len - len(q_ids) - 4)

        pair_seqs: list[list[int]] = []
        for p in passages:
            clean_p = unicodedata.normalize("NFC", p).strip()
            p_ids: list[int] = (
                tok.encode(clean_p[:8000], add_special_tokens=False).ids[:max_p_tokens]
                if clean_p
                else []
            )
            pair_seqs.append([0, *q_ids, 2, 2, *p_ids, 2])

        order = sorted(range(len(passages)), key=lambda i: len(pair_seqs[i]))
        scores_by_orig: list[float] = [0.0] * len(passages)

        # Length-sorted micro-batches balance padding minimization and weight-streaming reuse
        safe_batch = max(1, min(batch_size, 12))
        for b_start in range(0, len(order), safe_batch):
            batch_indices = order[b_start : b_start + safe_batch]
            seqs = [pair_seqs[i] for i in batch_indices]
            seq_max = max(len(s) for s in seqs)

            input_ids = np.ones((len(seqs), seq_max), dtype=np.int64)
            attention_mask = np.zeros((len(seqs), seq_max), dtype=np.int64)
            for row_i, s in enumerate(seqs):
                input_ids[row_i, : len(s)] = s
                attention_mask[row_i, : len(s)] = 1

            raw_logits = sess.run(
                ["logits"],
                {"input_ids": input_ids, "attention_mask": attention_mask},
            )[0].reshape(-1)

            clipped = np.clip(np.asarray(raw_logits, dtype=np.float64), -50.0, 50.0)
            probs = 1.0 / (1.0 + np.exp(-clipped))
            for row_i, orig_idx in enumerate(batch_indices):
                val = float(probs[row_i])
                scores_by_orig[orig_idx] = round(val, 6) if np.isfinite(val) else 0.0

        ranked = [
            RerankItem(index=i, score=scores_by_orig[i], text=passages[i])
            for i in range(len(passages))
        ]
        ranked.sort(key=lambda item: (-item.score, item.index))
        return ranked[:top_k] if top_k is not None else ranked

    async def rerank_async(
        self,
        query: str,
        passages: list[str],
        top_k: int | None = None,
        batch_size: int = 8,
        max_length: int | None = None,
    ) -> list[RerankItem]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._get_executor(), self.rerank, query, passages, top_k, batch_size, max_length
        )

    def enrich_article(
        self,
        *,
        title: str,
        clean_content: str,
        lead_excerpt: str | None,
        source_name: str,
        lang: str,
        published_at: datetime,
    ) -> ArticleEnrichmentResult:
        """Execute full Step P2.2 enrichment: Sentiment, GLiNER Entities, and Hybrid Chunks."""
        t_total = time.perf_counter()

        t_sent = time.perf_counter()
        sentiment = self.predict_sentiment(title, clean_content, lead_excerpt)
        sent_ms = round((time.perf_counter() - t_sent) * 1000.0, 2)

        t_ner = time.perf_counter()
        entities = self.extract_entities(title, clean_content, lead_excerpt)
        ner_ms = round((time.perf_counter() - t_ner) * 1000.0, 2)

        _, _, chunker = self._ensure_bge_loaded()
        t_chunk = time.perf_counter()
        drafts = chunker.chunk_article(
            clean_content=clean_content,
            title=title,
            source_name=source_name,
            lang=lang,
            published_at=published_at,
        )
        chunk_ms = round((time.perf_counter() - t_chunk) * 1000.0, 2)

        lead_snippet = (lead_excerpt or clean_content[:280]).strip()
        event_rep_text = f"{title.strip()} — {lead_snippet}".strip(" —")

        t_emb = time.perf_counter()
        all_texts_to_embed = [event_rep_text, *[d.contextualized_text for d in drafts]]
        all_embeddings = self.embed_texts(all_texts_to_embed)
        emb_ms = round((time.perf_counter() - t_emb) * 1000.0, 2)

        title_lead_dense = all_embeddings[0].dense
        enriched_chunks = [
            EnrichedChunk(
                chunk_index=draft.chunk_index,
                chunk_text=draft.chunk_text,
                contextualized_text=draft.contextualized_text,
                token_count=draft.token_count,
                embedding=emb,
            )
            for draft, emb in zip(drafts, all_embeddings[1:], strict=True)
        ]

        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        return ArticleEnrichmentResult(
            sentiment=sentiment,
            entities=entities,
            title_lead_dense_embedding=title_lead_dense,
            chunks=enriched_chunks,
            timings_ms={
                "sentiment_ms": sent_ms,
                "gliner_ms": ner_ms,
                "chunking_ms": chunk_ms,
                "bge_m3_ms": emb_ms,
                "total_ms": total_ms,
            },
        )

    async def enrich_article_async(
        self,
        *,
        title: str,
        clean_content: str,
        lead_excerpt: str | None,
        source_name: str,
        lang: str,
        published_at: datetime,
    ) -> ArticleEnrichmentResult:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._get_executor(),
            lambda: self.enrich_article(
                title=title,
                clean_content=clean_content,
                lead_excerpt=lead_excerpt,
                source_name=source_name,
                lang=lang,
                published_at=published_at,
            ),
        )

    def health_snapshot(self) -> NLPServiceHealth:
        """Non-blocking inspection of configured/loaded ONNX models for /api/v1/system/health."""

        def _status(
            name: str,
            sess: ort.InferenceSession | None,
            loaded_path: Path | None,
            cfg_dir: str,
        ) -> NLPModelStatus:
            candidate = loaded_path or (Path(cfg_dir) / "model_int8.onnx")
            exists_on_disk = candidate.exists()
            return NLPModelStatus(
                name=name,
                loaded=sess is not None,
                model_path=str(candidate) if (sess is not None or exists_on_disk) else cfg_dir,
                size_mb=_file_size_mb(candidate) if exists_on_disk else 0.0,
                quantized_int8="int8" in candidate.name.lower(),
            )

        models = {
            "sentiment": _status(
                "xlm-roberta-sentiment",
                self._sentiment_sess,
                self._sentiment_path,
                self.settings.nlp_sentiment_model_dir,
            ),
            "gliner": _status(
                "gliner-multi-v2.1",
                self._gliner_sess,
                self._gliner_path,
                self.settings.nlp_gliner_model_dir,
            ),
            "bge_m3": _status(
                "bge-m3-hybrid",
                self._bge_sess,
                self._bge_path,
                self.settings.nlp_bge_m3_model_dir,
            ),
            "reranker": _status(
                "bge-reranker-v2-m3",
                self._reranker_sess,
                self._reranker_path,
                self.settings.nlp_reranker_model_dir,
            ),
        }
        all_present_or_loaded = all(
            m.loaded or Path(m.model_path).exists() for m in models.values()
        )
        return NLPServiceHealth(
            ready=all_present_or_loaded and not self._closed,
            intra_op_threads=self.settings.nlp_intra_op_threads,
            worker_concurrency=self.settings.nlp_worker_concurrency,
            models=models,
        )

    def close(self) -> None:
        global _singleton_service
        with self._init_lock:
            if not self._closed:
                self._closed = True
                if self._executor is not None:
                    self._executor.shutdown(wait=False)
                    self._executor = None
                self._sentiment_sess = None
                self._gliner_sess = None
                self._bge_sess = None
                self._reranker_sess = None
        with _singleton_lock:
            if _singleton_service is self:
                _singleton_service = None


_singleton_lock = threading.Lock()
_singleton_service: NLPInferenceService | None = None


def get_nlp_service() -> NLPInferenceService:
    """Return process-wide singleton NLPInferenceService sharing ONNX weights across requests."""
    global _singleton_service
    if _singleton_service is None or _singleton_service._closed:
        with _singleton_lock:
            if _singleton_service is None or _singleton_service._closed:
                _singleton_service = NLPInferenceService()
    return _singleton_service
