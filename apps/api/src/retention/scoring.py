"""RET-02 deterministic scoring over an event snapshot (v1 baseline + v2 calibration)."""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

from src.core.config import Settings
from src.core.retention import ensure_utc
from src.ingestion.quality_gate import hamming_distance_64
from src.nlp.enrichment import decode_embedding_bytes
from src.retention.representative import select_representatives
from src.retention.single_source_v2 import (
    SingleSourceEvidenceResult,
    analyze_single_source_evidence,
    detect_external_repost_attribution,
    is_v2_single_source_policy,
    normalize_publisher_id,
)

SOURCE_POINTS = (0, 10, 18, 25)
COVERAGE_POINTS = (0, 15, 20)
NOVELTY_POINTS = ((0.80, 20), (0.90, 15), (0.95, 8))
SIZE_POINTS = (0, 4, 7, 7, 7, 10)
SPAN_BONUS = 5
ENTITY_POINTS, ENTITY_CAP = 2, 10
METADATA_POINTS, EXCERPT_POINTS, LENGTH_POINTS = 4, 2, 2
_TIER_RANK = {"standard": 0, "important": 1, "high_value": 2}


@dataclass(frozen=True, slots=True)
class Candidate:
    id: UUID
    published_at: datetime
    lang: str
    source_slug: str
    title: str
    lead_excerpt: str | None
    clean_content: str
    event_embedding: bytes | None
    entities: frozenset[str]
    relevant_entities: frozenset[str]
    simhash: int | None
    locked_tier: str | None = None
    cluster_id: UUID | None = None
    clustering_verified: bool = True


@dataclass(frozen=True, slots=True)
class Decision:
    importance_score: int | None
    retention_tier: str
    score_breakdown: dict[str, int]
    decision_reasons: list[str]
    retain_until: datetime | None
    is_cluster_representative: bool


def _publisher_groups(
    items: list[Candidate],
    max_hamming: int,
    *,
    use_v2_normalization: bool = False,
) -> tuple[dict[UUID, str], dict[UUID, str | None], list[str]]:
    """Normalize source slugs to publishers and merge syndicated near-copies transitively."""
    publishers = [
        normalize_publisher_id(item.source_slug)
        if use_v2_normalization
        else item.source_slug.strip().casefold().partition("_")[0]
        for item in items
    ]
    parent = {publisher: publisher for publisher in publishers}
    merge_reasons: list[str] = []

    def root(key: str) -> str:
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    repost_attributions: dict[UUID, str | None] = {item.id: None for item in items}
    if use_v2_normalization:
        for i, item in enumerate(items):
            attr = detect_external_repost_attribution(
                item.title, item.lead_excerpt, item.clean_content, publishers[i]
            )
            repost_attributions[item.id] = attr
            if attr and attr in parent:
                parent[root(publishers[i])] = root(attr)
                merge_reasons.append(f"attribution:{publishers[i]}->{attr}")

    for i, item in enumerate(items):
        if item.simhash is None:
            continue
        for j in range(i):
            other = items[j]
            if other.simhash is None or item.lang != other.lang:
                continue
            if hamming_distance_64(item.simhash, other.simhash) <= max_hamming:
                r_i, r_j = root(publishers[i]), root(publishers[j])
                if r_i != r_j:
                    parent[r_i] = r_j
                    merge_reasons.append(f"simhash:{r_i}->{r_j}")
                if use_v2_normalization and repost_attributions[item.id] is None:
                    repost_attributions[item.id] = f"simhash_copy_of:{other.id}"

    groups = {item.id: root(publishers[i]) for i, item in enumerate(items)}
    return groups, repost_attributions, merge_reasons


def _quality(item: Candidate) -> int:
    length = len(item.clean_content.strip())
    return (
        METADATA_POINTS
        + EXCERPT_POINTS * bool((item.lead_excerpt or "").strip())
        + LENGTH_POINTS * (int(length >= 1000) + int(length >= 2000))
    )


def _vector(item: Candidate) -> NDArray[np.float32] | None:
    if not item.event_embedding or len(item.event_embedding) != 4096:
        return None
    vector: NDArray[np.float32] = decode_embedding_bytes(item.event_embedding)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm == 0:
        return None
    vector /= norm
    return vector


def _v1_tier(score: int, settings: Settings) -> str:
    if score >= settings.news_high_value_score_threshold:
        return "high_value"
    if score >= settings.news_important_score_threshold:
        return "important"
    return "standard"


def score_cluster_detailed(
    items: list[Candidate], settings: Settings
) -> tuple[dict[UUID, Decision], dict[UUID, dict[str, Any]]]:
    """Score in UTC publication order, breaking ties by UUID, and emit diagnostic telemetry."""
    use_v2 = is_v2_single_source_policy(settings.news_retention_policy_version)
    results: dict[UUID, Decision] = {}
    diagnostics: dict[UUID, dict[str, Any]] = {}
    valid: list[Candidate] = []
    vectors: dict[UUID, NDArray[np.float32]] = {}

    for item in items:
        if use_v2 and not item.clustering_verified:
            results[item.id] = Decision(
                None, "pending_review", {}, ["unclustered_or_incomplete_nlp"], None, False
            )
            diagnostics[item.id] = {
                "policy_version": settings.news_retention_policy_version,
                "cluster_kind": "unclustered",
                "data_status": "unclustered_or_incomplete_nlp",
            }
            continue
        vector = _vector(item)
        if not (
            item.title
            and item.title.strip()
            and item.source_slug
            and item.source_slug.strip()
            and item.published_at
            and item.lang in {"vi", "en"}
            and item.clean_content
            and item.clean_content.strip()
            and vector is not None
        ):
            reason = "missing_or_invalid_embedding" if vector is None else "missing_metadata"
            results[item.id] = Decision(None, "pending_review", {}, [reason], None, False)
            diagnostics[item.id] = {
                "policy_version": settings.news_retention_policy_version,
                "data_status": reason,
            }
            continue
        valid.append(replace(item, published_at=ensure_utc(item.published_at)))
        vectors[item.id] = vector

    if not valid:
        return results, diagnostics

    valid.sort(key=lambda item: (item.published_at, item.id))
    groups, repost_attributions, merge_reasons = _publisher_groups(
        valid, settings.ingest_near_dup_hamming_max, use_v2_normalization=use_v2
    )
    unique_publishers = set(groups.values())
    diversity = SOURCE_POINTS[min(len(unique_publishers), 4) - 1]
    vi = {groups[item.id] for item in valid if item.lang == "vi"}
    en = {groups[item.id] for item in valid if item.lang == "en"}
    coverage = COVERAGE_POINTS[min(len(vi), len(en), 2)]
    significance = SIZE_POINTS[min(len(valid), 6) - 1]
    if valid[-1].published_at - valid[0].published_at >= timedelta(hours=12):
        significance += SPAN_BONUS

    if len(valid) == 1:
        cluster_kind = "standalone_single"
    elif len(unique_publishers) == 1:
        cluster_kind = "single_publisher_multi"
    else:
        cluster_kind = "multi_publisher"

    v1_breakdowns: dict[UUID, dict[str, int]] = {}
    for i, item in enumerate(valid):
        # Dot products of unit vectors give cosine; avoid a full pairwise matrix.
        similarity = max(
            (float(vectors[item.id] @ vectors[valid[j].id]) for j in range(i)), default=-1.0
        )
        novelty = next(
            (points for limit, points in NOVELTY_POINTS if round(similarity, 6) < limit), 0
        )
        v1_breakdowns[item.id] = {
            "source_diversity": diversity,
            "bilingual_coverage": coverage,
            "novelty": novelty,
            "event_significance": significance,
            "entity_relevance": min(
                ENTITY_CAP, ENTITY_POINTS * len(item.entities & item.relevant_entities)
            ),
            "content_quality": _quality(item),
        }

    days = {
        "standard": settings.news_retention_days,
        "important": settings.news_important_retention_days,
        "high_value": settings.news_high_value_retention_days,
    }

    if not use_v2:
        # Preserve exact v1 baseline logic without modification.
        reserved = sum(
            item.id in results and item.locked_tier in {"important", "high_value"} for item in items
        )
        selections = select_representatives(
            valid, groups, vectors, v1_breakdowns, settings, reserved
        )
        for item in valid:
            tier, reason = selections[item.id]
            breakdown = v1_breakdowns[item.id]
            results[item.id] = Decision(
                sum(breakdown.values()),
                tier,
                breakdown,
                [reason],
                item.published_at + timedelta(days=days[tier]),
                tier != "standard",
            )
            diagnostics[item.id] = {
                "policy_version": settings.news_retention_policy_version,
                "winning_scale": "v1",
                "v1_score": sum(breakdown.values()),
                "v1_breakdown": dict(breakdown),
                "cluster_kind": cluster_kind,
                "publisher_count": len(unique_publishers),
                "article_count": len(valid),
                "languages": sorted({c.lang for c in valid}),
            }
        return results, diagnostics

    # --- v2 single-source calibration branch (Spec 10 Section 3.2 & 3.3) ---
    eligible_for_rep: list[Candidate] = []
    winning_breakdowns: dict[UUID, dict[str, int]] = {}
    winning_scores: dict[UUID, int] = {}
    winning_scales: dict[UUID, str] = {}
    pre_rep_tiers: dict[UUID, str] = {}
    ss_results: dict[UUID, SingleSourceEvidenceResult | None] = {}
    blocked_promotion_ids: set[UUID] = set()

    for item in valid:
        v1_bd = v1_breakdowns[item.id]
        v1_score = sum(v1_bd.values())
        v1_tier = _v1_tier(v1_score, settings)
        # Long standalone Vietnamese analytical syntheses (>=3500 chars) citing external wires
        # as references are NOT shallow repost duplicates unless an earlier peer covers the event.
        raw_repost = repost_attributions[item.id]
        is_repost = raw_repost is not None and (
            len(valid) >= 2 or len(item.clean_content.strip()) < 3500
        )

        ss_res: SingleSourceEvidenceResult | None = None
        if not is_repost:
            ss_res = analyze_single_source_evidence(
                title=item.title,
                lead_excerpt=item.lead_excerpt,
                clean_content=item.clean_content,
                lang=item.lang,
                settings=settings,
                source_slug=item.source_slug,
            )
        else:
            # Explicit external wire-repost / compilation without own reporting stays standard
            v1_tier = "standard"
            blocked_promotion_ids.add(item.id)
        ss_results[item.id] = ss_res

        if ss_res is not None and ss_res.conflict_pending_review:
            reasons = ["promotional_evidence_conflict", *ss_res.evidence_codes]
            results[item.id] = Decision(None, "pending_review", {}, reasons, None, False)
            diagnostics[item.id] = {
                "policy_version": settings.news_retention_policy_version,
                "winning_scale": "pending_review",
                "v1_score": v1_score,
                "v1_breakdown": dict(v1_bd),
                "single_source_score": ss_res.total_score,
                "single_source_breakdown": ss_res.breakdown,
                "evidence_codes": list(ss_res.evidence_codes),
                "cluster_kind": cluster_kind,
                "publisher_count": len(unique_publishers),
                "article_count": len(valid),
                "languages": sorted({c.lang for c in valid}),
                "publisher_merge_reasons": list(merge_reasons),
                "repost_attributed_to": repost_attributions[item.id],
                "pre_rep_tier": "pending_review",
                "post_rep_tier": "pending_review",
            }
            continue

        eligible_for_rep.append(item)
        if ss_res is not None and (
            _TIER_RANK[ss_res.proposed_tier] > _TIER_RANK[v1_tier]
            or (
                ss_res.proposed_tier != "standard"
                and ss_res.proposed_tier == v1_tier
                and ss_res.total_score > v1_score
            )
        ):
            winning_scales[item.id] = "single_source_s"
            winning_breakdowns[item.id] = ss_res.breakdown
            winning_scores[item.id] = ss_res.total_score
            pre_rep_tiers[item.id] = ss_res.proposed_tier
        else:
            winning_scales[item.id] = "v1"
            winning_breakdowns[item.id] = v1_bd
            winning_scores[item.id] = v1_score
            pre_rep_tiers[item.id] = v1_tier

    # A finalized article that lost its embedding or hit conflict still occupies an archive slot.
    reserved = sum(
        item.id in results and item.locked_tier in {"important", "high_value"} for item in items
    )
    selections = select_representatives(
        eligible_for_rep,
        groups,
        vectors,
        winning_breakdowns,
        settings,
        reserved,
        precomputed_tiers=pre_rep_tiers,
        scores_override=winning_scores,
        use_canonical_numbers=True,
        blocked_promotion_ids=blocked_promotion_ids,
    )

    for item in eligible_for_rep:
        final_tier, rep_reason = selections[item.id]
        pre_tier = pre_rep_tiers[item.id]
        scale = winning_scales[item.id]
        ss_res = ss_results[item.id]
        final_reasons: list[str] = [rep_reason]
        if scale == "single_source_s":
            final_reasons.append("single_source_evidence_scale")
        elif repost_attributions[item.id] is not None:
            final_reasons.append(f"repost_blocked:{repost_attributions[item.id]}")
        if ss_res is not None:
            if ss_res.block_reason:
                final_reasons.append(ss_res.block_reason)
            final_reasons.extend(ss_res.evidence_codes)
        if pre_tier != final_tier:
            final_reasons.append(f"pre_rep_tier:{pre_tier}->post_rep_tier:{final_tier}")

        results[item.id] = Decision(
            winning_scores[item.id],
            final_tier,
            winning_breakdowns[item.id],
            final_reasons,
            item.published_at + timedelta(days=days[final_tier]),
            final_tier != "standard",
        )
        v1_bd = v1_breakdowns[item.id]
        diagnostics[item.id] = {
            "policy_version": settings.news_retention_policy_version,
            "winning_scale": scale,
            "v1_score": sum(v1_bd.values()),
            "v1_breakdown": dict(v1_bd),
            "single_source_score": ss_res.total_score if ss_res is not None else None,
            "single_source_breakdown": ss_res.breakdown if ss_res is not None else None,
            "evidence_codes": list(ss_res.evidence_codes) if ss_res is not None else [],
            "cluster_kind": cluster_kind,
            "publisher_count": len(unique_publishers),
            "article_count": len(valid),
            "languages": sorted({c.lang for c in valid}),
            "publisher_merge_reasons": list(merge_reasons),
            "repost_attributed_to": repost_attributions[item.id],
            "pre_rep_tier": pre_tier,
            "post_rep_tier": final_tier,
        }

    return results, diagnostics


def score_cluster(items: list[Candidate], settings: Settings) -> dict[UUID, Decision]:
    """Score in UTC publication order, breaking ties by UUID. Store only O(n*d) vectors."""
    decisions, _ = score_cluster_detailed(items, settings)
    return decisions
