"""Deterministic 28-feature causal & structural extractor + transformer text formatter (v4-onnx-01).

Strictly generalizable signals (ZERO hardcoded article UUIDs, URLs, or memorized titles).
Mirrored 1:1 in apps/api/src/retention/onnx_v4.py so training and runtime stay bit-compatible.
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

import numpy as np
from numpy.typing import NDArray

FEATURE_SCHEMA_VERSION = "v4-feat-28-r1"

FEATURE_NAMES: tuple[str, ...] = (
    "is_vi",
    "is_en",
    "log_body_chars",
    "log_word_count",
    "log_paragraph_count",
    "log_title_chars",
    "has_lead_excerpt",
    "avg_paragraph_words_scaled",
    "log_number_count",
    "log_large_metric_count",
    "log_quote_count",
    "has_formal_doc_marker",
    "has_regulatory_gov_marker",
    "has_scientific_research_marker",
    "has_wire_repost_marker",
    "has_ephemeral_price_marker",
    "has_promo_or_pr_marker",
    "has_shell_marker",
    "log_entity_count",
    "log_cluster_size",
    "log_distinct_publishers",
    "is_standalone",
    "is_earliest_in_cluster",
    "has_earlier_peer",
    "max_earlier_peer_cos",
    "max_same_lang_earlier_cos",
    "body_len_ratio_vs_max_peer",
    "has_cross_lingual_peer",
)
NUM_RETENTION_FEATURES = len(FEATURE_NAMES)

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


def normalize_publisher_family(source_slug: str) -> str:
    clean = unicodedata.normalize("NFC", source_slug or "").strip().casefold()
    return re.split(r"[_:/-]+", clean, maxsplit=1)[0] or "unknown"


def extract_retention_features(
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
    """Compute the canonical 28-element float32 feature vector for retention classification."""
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

    feats = np.array(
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
    if feats.shape != (NUM_RETENTION_FEATURES,):
        raise RuntimeError(f"Unexpected retention feature shape: {feats.shape}")
    return feats


def format_retention_transformer_text(
    *,
    lang: str,
    title: str,
    lead_excerpt: str | None,
    clean_content: str,
    cluster_size_causal: int,
    max_earlier_peer_cos: float,
    has_earlier_peer: bool,
) -> str:
    """Build head+tail context-rich text for XLM-R / mDeBERTa-v3 (512-token budget)."""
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


def compute_causal_cluster_context(
    target: dict[str, Any],
    cluster_members: list[dict[str, Any]],
    embeddings_by_id: dict[str, NDArray[np.float32] | None],
) -> dict[str, Any]:
    """Extract causal day-7 cluster peer stats for a snapshot/dataset article."""
    aid = str(target["article_id"])
    t_pub = str(target["published_at"])
    t_lang = str(target["lang"])
    t_vec = embeddings_by_id.get(aid)

    pubs = {normalize_publisher_family(str(m.get("source_slug", ""))) for m in cluster_members}
    langs = {str(m.get("lang", "")) for m in cluster_members}
    earlier_peers = [
        m for m in cluster_members if str(m["article_id"]) != aid and str(m["published_at"]) < t_pub
    ]
    other_peers = [m for m in cluster_members if str(m["article_id"]) != aid]
    is_earliest = len(earlier_peers) == 0

    max_earlier_cos = 0.0
    max_same_lang_cos = 0.0
    if t_vec is not None:
        for peer in earlier_peers:
            p_vec = embeddings_by_id.get(str(peer["article_id"]))
            if p_vec is None:
                continue
            cos = float(np.clip(float(t_vec @ p_vec), 0.0, 1.0))
            if cos > max_earlier_cos:
                max_earlier_cos = cos
            if str(peer.get("lang", "")) == t_lang and cos > max_same_lang_cos:
                max_same_lang_cos = cos

    max_peer_chars = max(
        (len(str(m.get("clean_content", "")).strip()) for m in other_peers),
        default=0,
    )
    return {
        "cluster_size_causal": max(1, len(cluster_members)),
        "distinct_publishers_causal": max(1, len(pubs)),
        "is_earliest_in_cluster": is_earliest,
        "has_earlier_peer": len(earlier_peers) > 0,
        "max_earlier_peer_cos": max_earlier_cos,
        "max_same_lang_earlier_cos": max_same_lang_cos,
        "max_peer_body_chars": max_peer_chars,
        "has_cross_lingual_peer": ("vi" in langs and "en" in langs),
    }
