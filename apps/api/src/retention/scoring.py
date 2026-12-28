"""RET-02 deterministic scoring over an event snapshot. No model or DB calls."""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

from src.core.config import Settings
from src.core.retention import ensure_utc
from src.ingestion.quality_gate import hamming_distance_64
from src.nlp.enrichment import decode_embedding_bytes
from src.retention.representative import select_representatives

SOURCE_POINTS = (0, 10, 18, 25)
COVERAGE_POINTS = (0, 15, 20)
NOVELTY_POINTS = ((0.80, 20), (0.90, 15), (0.95, 8))
SIZE_POINTS = (0, 4, 7, 7, 7, 10)
SPAN_BONUS = 5
ENTITY_POINTS, ENTITY_CAP = 2, 10
METADATA_POINTS, EXCERPT_POINTS, LENGTH_POINTS = 4, 2, 2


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


@dataclass(frozen=True, slots=True)
class Decision:
    importance_score: int | None
    retention_tier: str
    score_breakdown: dict[str, int]
    decision_reasons: list[str]
    retain_until: datetime | None
    is_cluster_representative: bool


def _publisher_groups(items: list[Candidate], max_hamming: int) -> dict[UUID, str]:
    """Seed slugs use publisher_section. Merge syndicated publishers transitively."""
    publishers = [item.source_slug.strip().casefold().partition("_")[0] for item in items]
    parent = {publisher: publisher for publisher in publishers}

    def root(key: str) -> str:
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for i, item in enumerate(items):
        if item.simhash is None:
            continue
        for j in range(i):
            other = items[j]
            if other.simhash is None or item.lang != other.lang:
                continue
            if hamming_distance_64(item.simhash, other.simhash) <= max_hamming:
                parent[root(publishers[i])] = root(publishers[j])
    return {item.id: root(publishers[i]) for i, item in enumerate(items)}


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


def score_cluster(items: list[Candidate], settings: Settings) -> dict[UUID, Decision]:
    """Score in UTC publication order, breaking ties by UUID. Store only O(n*d) vectors."""
    results: dict[UUID, Decision] = {}
    valid: list[Candidate] = []
    vectors: dict[UUID, NDArray[np.float32]] = {}
    for item in items:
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
            continue
        valid.append(replace(item, published_at=ensure_utc(item.published_at)))
        vectors[item.id] = vector
    if not valid:
        return results

    valid.sort(key=lambda item: (item.published_at, item.id))
    groups = _publisher_groups(valid, settings.ingest_near_dup_hamming_max)
    diversity = SOURCE_POINTS[min(len(set(groups.values())), 4) - 1]
    vi = {groups[item.id] for item in valid if item.lang == "vi"}
    en = {groups[item.id] for item in valid if item.lang == "en"}
    coverage = COVERAGE_POINTS[min(len(vi), len(en), 2)]
    significance = SIZE_POINTS[min(len(valid), 6) - 1]
    if valid[-1].published_at - valid[0].published_at >= timedelta(hours=12):
        significance += SPAN_BONUS

    breakdowns: dict[UUID, dict[str, int]] = {}
    for i, item in enumerate(valid):
        # Dot products of unit vectors give cosine; avoid a full pairwise matrix.
        similarity = max(
            (float(vectors[item.id] @ vectors[valid[j].id]) for j in range(i)), default=-1.0
        )
        novelty = next(
            (points for limit, points in NOVELTY_POINTS if round(similarity, 6) < limit), 0
        )
        breakdowns[item.id] = {
            "source_diversity": diversity,
            "bilingual_coverage": coverage,
            "novelty": novelty,
            "event_significance": significance,
            "entity_relevance": min(
                ENTITY_CAP, ENTITY_POINTS * len(item.entities & item.relevant_entities)
            ),
            "content_quality": _quality(item),
        }

    # A finalized article that lost its embedding still occupies an archive slot.
    reserved = sum(
        item.id in results and item.locked_tier in {"important", "high_value"} for item in items
    )
    selections = select_representatives(valid, groups, vectors, breakdowns, settings, reserved)
    days = {
        "standard": settings.news_retention_days,
        "important": settings.news_important_retention_days,
        "high_value": settings.news_high_value_retention_days,
    }
    for item in valid:
        tier, reason = selections[item.id]
        breakdown = breakdowns[item.id]
        results[item.id] = Decision(
            sum(breakdown.values()),
            tier,
            breakdown,
            [reason],
            item.published_at + timedelta(days=days[tier]),
            tier != "standard",
        )
    return results
