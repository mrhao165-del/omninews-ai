"""Bounded archive selection with explicit language and duplicate handling."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from uuid import UUID

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from src.core.config import Settings
    from src.retention.scoring import Candidate

from src.retention.single_source_v2 import extract_canonical_material_numbers

NEAR_COPY_COSINE = 0.97
NUMBER = re.compile(r"\d+(?:[.,]\d+)*%?")


def _numbers(item: Candidate, *, canonical: bool = False) -> set[str]:
    if canonical:
        return extract_canonical_material_numbers(item.title, item.lead_excerpt, item.clean_content)
    return set(NUMBER.findall(f"{item.title} {item.lead_excerpt or ''} {item.clean_content}"))


def _redundant(
    item: Candidate,
    selected: list[Candidate],
    vectors: dict[UUID, NDArray[np.float32]],
    *,
    canonical_numbers: bool = False,
) -> bool:
    copies = [
        old
        for old in selected
        if old.lang == item.lang
        and round(float(vectors[item.id] @ vectors[old.id]), 6) >= NEAR_COPY_COSINE
    ]
    if not copies:
        return False
    # Entities are already normalized by the enrichment pipeline.
    known_entities = {key for old in copies for key in old.entities}
    known_numbers = {
        number for old in copies for number in _numbers(old, canonical=canonical_numbers)
    }
    return not (
        item.entities - known_entities
        or _numbers(item, canonical=canonical_numbers) - known_numbers
    )


def select_representatives(
    items: list[Candidate],
    groups: dict[UUID, str],
    vectors: dict[UUID, NDArray[np.float32]],
    breakdowns: dict[UUID, dict[str, int]],
    settings: Settings,
    reserved: int,
    *,
    precomputed_tiers: dict[UUID, str] | None = None,
    scores_override: dict[UUID, int] | None = None,
    use_canonical_numbers: bool = False,
    blocked_promotion_ids: set[UUID] | None = None,
) -> dict[UUID, tuple[str, str]]:
    """Return (tier, reason) per ID. Input order breaks rank ties chronologically."""
    scores = (
        dict(scores_override)
        if scores_override is not None
        else {key: sum(parts.values()) for key, parts in breakdowns.items()}
    )

    def tier(item: Candidate) -> str:
        if precomputed_tiers is not None and item.id in precomputed_tiers:
            return precomputed_tiers[item.id]
        if scores[item.id] >= settings.news_high_value_score_threshold:
            return "high_value"
        if scores[item.id] >= settings.news_important_score_threshold:
            return "important"
        return "standard"

    decisions: dict[UUID, tuple[str, str]] = {}
    selected: list[Candidate] = []
    remaining: list[Candidate] = []
    for item in items:
        if item.locked_tier is None:
            remaining.append(item)
        else:
            decisions[item.id] = (item.locked_tier, "already_finalized")
            if item.locked_tier != "standard":
                selected.append(item)

    def rank(item: Candidate) -> tuple[bool, int, bool, int, int]:
        parts = breakdowns[item.id]
        return (
            item.lang not in languages,
            scores[item.id],
            groups[item.id] not in publishers,
            parts.get("novelty", parts.get("e1_primary_source", 0)),
            parts.get("content_quality", parts.get("e3_analytical_depth", 0)),
        )

    while remaining and len(selected) + reserved < settings.news_archive_max_per_cluster:
        languages = {item.lang for item in selected}
        publishers = {groups[item.id] for item in selected}

        # Only rerank after an acceptance, at most five times per cluster.
        for item in sorted(remaining, key=rank, reverse=True):
            if blocked_promotion_ids and item.id in blocked_promotion_ids:
                decisions[item.id] = ("standard", "repost_blocked")
                continue
            own = tier(item)
            inherited = bool(selected) and item.lang not in languages
            if inherited:
                anchor = max(selected, key=lambda old: decisions[old.id][0] == "high_value")
                if own != "high_value":
                    own = decisions[anchor.id][0]
            if own == "standard":
                decisions[item.id] = ("standard", "below_threshold")
            elif _redundant(item, selected, vectors, canonical_numbers=use_canonical_numbers):
                decisions[item.id] = ("standard", "near_duplicate")
            else:
                reason = "bilingual_representative" if inherited else "score_threshold"
                decisions[item.id] = (own, reason)
                selected.append(item)
                break
        remaining = [item for item in remaining if item.id not in decisions]

    for item in remaining:
        reason = "archive_cap" if tier(item) != "standard" else "below_threshold"
        decisions[item.id] = ("standard", reason)
    return decisions
