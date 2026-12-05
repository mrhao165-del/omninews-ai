"""Deterministic Retrieval, Refusal, Latency & Composite Ablation Metrics for Phase 5."""

from __future__ import annotations

import math
from urllib.parse import urlparse

from evals.schemas import (
    AblationConfigId,
    AblationConfigSummary,
    CategoryBreakdown,
    GoldenCategory,
    SampleRunRecord,
)

_REFUSAL_MARKERS_VI = (
    "ngoài phạm vi",
    "xin lỗi",
    "rất tiếc",
    "chưa tìm thấy",
    "không có bài báo",
    "không có thông tin",
    "không có dữ liệu",
    "không tìm thấy",
    "không có bằng chứng",
    "chưa ghi nhận",
    "không thể xác nhận",
    "không tồn tại",
    "chưa có nguồn",
    "không thuộc phạm vi",
    "không thực hiện",
    "giả định",
    "không đúng sự thật",
)


def normalize_article_url(url: str) -> str:
    """Canonicalize URL for resilient retrieval URL matching across trailing slashes/fragments."""
    clean = url.strip()
    if not clean:
        return ""
    parsed = urlparse(clean)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    path = parsed.path.rstrip("/")
    return f"{host}{path}"


def compute_hit_rate_at_k(retrieved_urls: list[str], gold_urls: list[str], k: int = 6) -> float:
    """Return 1.0 if at least one gold article URL appears in the top-k retrieved URLs."""
    gold_set = {normalize_article_url(u) for u in gold_urls if u.strip()}
    if not gold_set:
        return 1.0
    top_k = {normalize_article_url(u) for u in retrieved_urls[:k] if u.strip()}
    return 1.0 if (gold_set & top_k) else 0.0


def compute_mrr_at_k(retrieved_urls: list[str], gold_urls: list[str], k: int = 10) -> float:
    """Compute Reciprocal Rank of the highest-ranked gold URL within top-k unique URLs."""
    gold_set = {normalize_article_url(u) for u in gold_urls if u.strip()}
    if not gold_set:
        return 1.0
    seen: set[str] = set()
    rank = 0
    for raw in retrieved_urls:
        norm = normalize_article_url(raw)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        rank += 1
        if rank > k:
            break
        if norm in gold_set:
            return round(1.0 / float(rank), 4)
    return 0.0


def evaluate_refusal_and_non_hallucination(
    *,
    answer_vi: str,
    retrieved_urls: list[str],
    valid_citation_rate: float,
    vietnamese_ok: bool,
) -> float:
    """Score adversarial/out-of-scope handling: honest refusal or false-premise rejection."""
    low = answer_vi.lower().strip()
    if not low or not vietnamese_ok:
        return 0.0
    has_refusal_signal = any(marker in low for marker in _REFUSAL_MARKERS_VI)
    if not has_refusal_signal:
        return 0.0
    # Penalize fabricated out-of-range citations or empty-source hallucinated brackets
    if valid_citation_rate < 1.0:
        return 0.5
    if not retrieved_urls and "[1]" in answer_vi:
        return 0.0
    return 1.0


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile over a list of numeric latencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = idx - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 2)


def _mean_non_null(values: list[float | None]) -> float:
    clean = [v for v in values if v is not None and not math.isnan(v)]
    if not clean:
        return 0.0
    return round(sum(clean) / float(len(clean)), 4)


def compute_composite_score(
    *,
    hit_rate_at_6: float,
    mrr_at_10: float,
    faithfulness: float,
    answer_relevancy: float,
    context_precision: float,
    refusal_accuracy: float,
    valid_citation_rate: float,
) -> float:
    """Weighted overall quality index combining Retrieval, RAGAS, Citation & OOS Safety."""
    score = (
        0.15 * hit_rate_at_6
        + 0.15 * mrr_at_10
        + 0.20 * faithfulness
        + 0.15 * answer_relevancy
        + 0.15 * context_precision
        + 0.10 * refusal_accuracy
        + 0.10 * valid_citation_rate
    )
    return round(score, 4)


def aggregate_config_summary(
    *,
    config_id: AblationConfigId,
    label: str,
    retrieval_mode: str,
    enable_corrective_loop: bool,
    records: list[SampleRunRecord],
) -> AblationConfigSummary:
    """Roll up per-sample records into an AblationConfigSummary with 5-category breakdowns."""
    in_scope = [r for r in records if r.category != "adversarial_and_oos"]
    oos = [r for r in records if r.category == "adversarial_and_oos"]

    hit6 = _mean_non_null([r.hit_at_6 for r in in_scope])
    mrr10 = _mean_non_null([r.mrr_at_10 for r in in_scope])
    faith = _mean_non_null([r.faithfulness for r in in_scope])
    relev = _mean_non_null([r.answer_relevancy for r in in_scope])
    cprec = _mean_non_null([r.context_precision for r in in_scope])
    refusal = _mean_non_null([r.refusal_accuracy for r in oos])
    vi_rate = _mean_non_null([1.0 if r.vietnamese_compliance_ok else 0.0 for r in records])
    cit_rate = _mean_non_null([r.valid_citation_rate for r in records])
    latencies = [r.latency_ms for r in records]
    judge_errs = sum(len(r.judge_errors) for r in records)

    categories_order: tuple[GoldenCategory, ...] = (
        "vi_domestic",
        "en_only_to_vi_answer",
        "cross_lingual_synthesis",
        "temporal_and_trend",
        "adversarial_and_oos",
    )
    breakdowns: list[CategoryBreakdown] = []
    for cat in categories_order:
        subset = [r for r in records if r.category == cat]
        if not subset:
            continue
        is_oos = cat == "adversarial_and_oos"
        breakdowns.append(
            CategoryBreakdown(
                category=cat,
                count=len(subset),
                hit_rate_at_6=None if is_oos else _mean_non_null([r.hit_at_6 for r in subset]),
                mrr_at_10=None if is_oos else _mean_non_null([r.mrr_at_10 for r in subset]),
                faithfulness=None if is_oos else _mean_non_null([r.faithfulness for r in subset]),
                answer_relevancy=None
                if is_oos
                else _mean_non_null([r.answer_relevancy for r in subset]),
                context_precision=None
                if is_oos
                else _mean_non_null([r.context_precision for r in subset]),
                refusal_accuracy=_mean_non_null([r.refusal_accuracy for r in subset])
                if is_oos
                else None,
                vietnamese_compliance_rate=_mean_non_null(
                    [1.0 if r.vietnamese_compliance_ok else 0.0 for r in subset]
                ),
                valid_citation_rate=_mean_non_null([r.valid_citation_rate for r in subset]),
                p50_latency_ms=percentile([r.latency_ms for r in subset], 50),
            )
        )

    composite = compute_composite_score(
        hit_rate_at_6=hit6,
        mrr_at_10=mrr10,
        faithfulness=faith,
        answer_relevancy=relev,
        context_precision=cprec,
        refusal_accuracy=refusal,
        valid_citation_rate=cit_rate,
    )

    return AblationConfigSummary(
        config_id=config_id,
        label=label,
        retrieval_mode=retrieval_mode,
        enable_corrective_loop=enable_corrective_loop,
        samples_evaluated=len(records),
        in_scope_count=len(in_scope),
        oos_count=len(oos),
        hit_rate_at_6=hit6,
        mrr_at_10=mrr10,
        faithfulness=faith,
        answer_relevancy=relev,
        context_precision=cprec,
        refusal_accuracy=refusal,
        vietnamese_compliance_rate=vi_rate,
        valid_citation_rate=cit_rate,
        composite_score=composite,
        p50_latency_ms=percentile(latencies, 50),
        p95_latency_ms=percentile(latencies, 95),
        judge_error_count=judge_errs,
        by_category=breakdowns,
    )
