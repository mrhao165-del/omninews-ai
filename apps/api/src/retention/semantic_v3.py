"""v3-semantic-01 one-time ingestion semantic retention classifier + deterministic safety net.

Design invariants:
- Called ONCE per newly ingested article (or explicit backfill) via LLMRouter structured output.
- Hourly Modal retention cron runs with allow_llm=False -> ZERO LLM calls during hourly cron!
- All untrusted article text is sanitized and enclosed in <untrusted_news_context>.
- Fails CLOSED to `pending_review` (protected from deletion) when LLM providers are unavailable.
- Enforces deterministic duplicate/ephemeral overrides, score/tier consistency, and max-5 cap.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any, Literal, Protocol
from uuid import UUID

import numpy as np
import structlog
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from src.agent.llm_router import (
    AllLLMProvidersFailedError,
    LLMCallResult,
    LLMRouter,
    ProviderRole,
)
from src.core.config import Settings
from src.core.retention import ensure_utc
from src.nlp.enrichment import decode_embedding_bytes
from src.prompts.retention_v3 import (
    RETENTION_V3_PROMPT_VERSION,
    RETENTION_V3_SYSTEM_PROMPT,
    build_retention_v3_human_prompt,
)
from src.retention.representative import NEAR_COPY_COSINE, select_representatives
from src.retention.scoring import Candidate, Decision
from src.retention.single_source_v2 import (
    extract_canonical_material_numbers,
    normalize_publisher_id,
)

logger = structlog.get_logger(__name__)

V3_POLICY_PREFIX = "v3-semantic-"
V3_DEFAULT_POLICY_VERSION = "v3-semantic-02"
V3_RULESET_REVISION = f"semantic-v3-2026-12-29-r2:{RETENTION_V3_PROMPT_VERSION}"


class SemanticRetentionVerdict(BaseModel):
    """Structured LLM verdict for one-time archival retention classification."""

    retention_tier: Literal["standard", "important", "high_value"]
    is_duplicate_or_repost: bool = False
    is_ephemeral_or_promotional: bool = False
    primary_source_score: int = Field(ge=0, le=35)
    factual_depth_score: int = Field(ge=0, le=25)
    analytical_novelty_score: int = Field(ge=0, le=20)
    archival_reference_score: int = Field(ge=0, le=20)
    evidence_summary: str = Field(default="", max_length=600)
    rationale_vi: str = Field(min_length=1, max_length=700)


class StructuredLLMClient(Protocol):
    async def invoke_structured[TModel: BaseModel](
        self,
        schema: type[TModel],
        messages: Sequence[BaseMessage],
        *,
        role: ProviderRole = "fast",
    ) -> LLMCallResult[TModel]: ...


def is_v3_semantic_policy(policy_version: str) -> bool:
    """Return True when the active policy uses the v3 semantic retention classifier."""
    return policy_version.strip().startswith(V3_POLICY_PREFIX)


def _decode_unit_vec(raw: bytes | None) -> NDArray[np.float32] | None:
    if not raw or len(raw) != 4096:
        return None
    vec: NDArray[np.float32] = decode_embedding_bytes(raw)
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm == 0.0:
        return None
    return vec / norm


def _clamp_breakdown_to_tier(
    verdict: SemanticRetentionVerdict,
    effective_tier: Literal["standard", "important", "high_value"],
) -> tuple[int, dict[str, int]]:
    """Ensure sum(breakdown) == importance_score and falls strictly inside the tier score band."""
    caps = {
        "primary_source": 35,
        "factual_depth": 25,
        "analytical_novelty": 20,
        "archival_reference": 20,
    }
    vals = {
        "primary_source": max(0, min(35, int(verdict.primary_source_score))),
        "factual_depth": max(0, min(25, int(verdict.factual_depth_score))),
        "analytical_novelty": max(0, min(20, int(verdict.analytical_novelty_score))),
        "archival_reference": max(0, min(20, int(verdict.archival_reference_score))),
    }
    bands = {
        "standard": (0, 59),
        "important": (60, 79),
        "high_value": (80, 100),
    }
    lo, hi = bands[effective_tier]
    total = sum(vals.values())

    # Adjust deterministically if the LLM sub-scores drifted slightly outside the declared tier
    if total < lo:
        deficit = lo - total
        for key in ("primary_source", "factual_depth", "analytical_novelty", "archival_reference"):
            room = caps[key] - vals[key]
            add = min(room, deficit)
            vals[key] += add
            deficit -= add
            if deficit == 0:
                break
    elif total > hi:
        excess = total - hi
        for key in ("archival_reference", "analytical_novelty", "factual_depth", "primary_source"):
            cut = min(vals[key], excess)
            vals[key] -= cut
            excess -= cut
            if excess == 0:
                break
    return sum(vals.values()), vals


def verdict_to_decision(
    verdict: SemanticRetentionVerdict,
    *,
    published_at: datetime,
    settings: Settings,
    provider_name: str,
) -> tuple[Decision, bool]:
    """Convert a structured SemanticRetentionVerdict into a validated Decision + blocked flag."""
    days = {
        "standard": settings.news_retention_days,
        "important": settings.news_important_retention_days,
        "high_value": settings.news_high_value_retention_days,
    }
    reasons: list[str] = [f"semantic_v3:{provider_name}"]
    blocked_promotion = False

    effective_tier: Literal["standard", "important", "high_value"] = verdict.retention_tier
    if verdict.is_duplicate_or_repost:
        effective_tier = "standard"
        blocked_promotion = True
        reasons.append("semantic_duplicate_or_repost")
    elif verdict.is_ephemeral_or_promotional:
        effective_tier = "standard"
        blocked_promotion = True
        reasons.append("semantic_ephemeral_or_promotional")
    else:
        reasons.append(f"semantic_tier:{effective_tier}")

    score, breakdown = _clamp_breakdown_to_tier(verdict, effective_tier)
    if verdict.evidence_summary.strip():
        reasons.append(f"evidence:{verdict.evidence_summary.strip()[:160]}")
    reasons.append(f"rationale:{verdict.rationale_vi.strip()[:220]}")

    pub_utc = ensure_utc(published_at)
    decision = Decision(
        importance_score=score,
        retention_tier=effective_tier,
        score_breakdown=breakdown,
        decision_reasons=reasons,
        retain_until=pub_utc + timedelta(days=days[effective_tier]),
        is_cluster_representative=effective_tier != "standard",
    )
    return decision, blocked_promotion


def _is_deterministic_near_copy(
    item: Candidate,
    prior_items: list[Candidate],
    vectors: dict[UUID, NDArray[np.float32]],
) -> bool:
    """Fast zero-token check for same-language cosine >= 0.97 copy with zero new material facts."""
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


async def score_cluster_semantic_v3(
    items: list[Candidate],
    settings: Settings,
    *,
    router: StructuredLLMClient | None = None,
    cached_decisions: dict[UUID, Decision] | None = None,
    allow_llm: bool = False,
    semaphore: asyncio.Semaphore | None = None,
) -> tuple[dict[UUID, Decision], dict[UUID, dict[str, Any]]]:
    """Evaluate a cluster under v3-semantic-01 with one-time LLM scoring + deterministic guards.

    - When `allow_llm=False` (default for hourly cron): NEVER invokes any LLM. Reuses
      `cached_decisions` (previously computed at ingestion/backfill), and marks uncached valid
      articles `pending_review` (fail-closed) so they are protected from deletion until scored.
    - When `allow_llm=True` (ingestion / explicit backfill): invokes `router.invoke_structured`
      only for valid non-near-copy articles lacking a cached v3 decision.
    """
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
            diagnostics[item.id] = {
                "policy_version": settings.news_retention_policy_version,
                "winning_scale": "pending_review",
                "data_status": "unclustered_or_incomplete_nlp",
            }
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
            diagnostics[item.id] = {
                "policy_version": settings.news_retention_policy_version,
                "winning_scale": "pending_review",
                "data_status": reason,
            }
            continue
        valid.append(item)
        vectors[item.id] = vec
        groups[item.id] = normalize_publisher_id(item.source_slug)

    if not valid:
        return results, diagnostics

    sem = semaphore or asyncio.Semaphore(settings.news_retention_v3_llm_concurrency)
    active_router: StructuredLLMClient | None = (
        router if router is not None else (LLMRouter(settings) if allow_llm else None)
    )

    eligible_for_rep: list[Candidate] = []
    pre_rep_tiers: dict[UUID, str] = {}
    scores_map: dict[UUID, int] = {}
    breakdowns_map: dict[UUID, dict[str, int]] = {}
    base_reasons_map: dict[UUID, list[str]] = {}
    blocked_promotion_ids: set[UUID] = set()
    llm_providers_used: dict[UUID, str] = {}

    async def _classify_one(idx: int, item: Candidate) -> tuple[Decision, bool, str]:
        prior = valid[:idx]
        # 1. Reuse existing v3 semantic decision (0 LLM calls!)
        if item.id in cached:
            prev = cached[item.id]
            was_blocked = any(
                r in {"semantic_duplicate_or_repost", "semantic_ephemeral_or_promotional"}
                for r in prev.decision_reasons
            )
            rep_stage_tags = {
                "score_threshold",
                "below_threshold",
                "bilingual_representative",
                "archive_cap",
                "near_duplicate",
                "repost_blocked",
            }
            clean_reasons = [
                r
                for r in prev.decision_reasons
                if r not in rep_stage_tags and not r.startswith("pre_rep_tier:")
            ]
            clean_prev = Decision(
                importance_score=prev.importance_score,
                retention_tier=prev.retention_tier,
                score_breakdown=dict(prev.score_breakdown),
                decision_reasons=clean_reasons,
                retain_until=prev.retain_until,
                is_cluster_representative=prev.is_cluster_representative,
            )
            return clean_prev, was_blocked, "cached_v3"

        # 2. Deterministic zero-token near-copy guard
        if _is_deterministic_near_copy(item, prior, vectors):
            dec = Decision(
                importance_score=10,
                retention_tier="standard",
                score_breakdown={
                    "primary_source": 0,
                    "factual_depth": 5,
                    "analytical_novelty": 0,
                    "archival_reference": 5,
                },
                decision_reasons=["semantic_v3:deterministic_near_copy", "near_duplicate"],
                retain_until=ensure_utc(item.published_at) + timedelta(days=days["standard"]),
                is_cluster_representative=False,
            )
            return dec, True, "deterministic_near_copy"

        # 3. Hourly cron (allow_llm=False): fail closed to pending_review with ZERO LLM calls
        if not allow_llm or active_router is None:
            return (
                Decision(
                    None,
                    "pending_review",
                    {},
                    ["semantic_v3_awaiting_initial_classification"],
                    None,
                    False,
                ),
                True,
                "deferred_no_llm",
            )

        # 4. Build causal peers context (peers existing at <= published_at + 7d)
        item_pub = ensure_utc(item.published_at)
        cutoff = item_pub + timedelta(days=7)
        causal_peers: list[dict[str, Any]] = []
        for other in valid:
            if other.id == item.id:
                continue
            other_pub = ensure_utc(other.published_at)
            if other_pub <= cutoff:
                if other_pub < item_pub:
                    timing = "EARLIER_PEER"
                elif other_pub > item_pub:
                    timing = "LATER_PEER"
                else:
                    timing = "SAME_TIME_PEER"
                causal_peers.append(
                    {
                        "timing": timing,
                        "peer_publisher": groups[other.id],
                        "peer_lang": other.lang,
                        "peer_published_at": other_pub.isoformat(),
                        "peer_body_chars": len(other.clean_content.strip()),
                        "cosine_to_target": round(float(vectors[item.id] @ vectors[other.id]), 3),
                        "peer_title": other.title,
                    }
                )

        human_prompt = build_retention_v3_human_prompt(
            title=item.title,
            lead_excerpt=item.lead_excerpt,
            clean_content=item.clean_content,
            source_slug=item.source_slug,
            publisher=groups[item.id],
            lang=item.lang,
            published_at_iso=ensure_utc(item.published_at).isoformat(),
            causal_peers=causal_peers,
        )
        messages = [
            SystemMessage(content=RETENTION_V3_SYSTEM_PROMPT),
            HumanMessage(content=human_prompt),
        ]

        try:
            async with sem:
                res = await active_router.invoke_structured(
                    SemanticRetentionVerdict,
                    messages,
                    role="fast",
                )
            dec, blocked = verdict_to_decision(
                res.value,
                published_at=item.published_at,
                settings=settings,
                provider_name=res.provider_used,
            )
            return dec, blocked, res.provider_used
        except (AllLLMProvidersFailedError, Exception) as exc:
            logger.warning(
                "semantic_v3_classification_failed_closed",
                article_id=str(item.id),
                error_type=type(exc).__name__,
                error=str(exc)[:180],
            )
            return (
                Decision(
                    None,
                    "pending_review",
                    {},
                    ["semantic_llm_unavailable", f"error:{type(exc).__name__}"],
                    None,
                    False,
                ),
                True,
                "llm_failed_closed",
            )

    classified = await asyncio.gather(*(_classify_one(i, item) for i, item in enumerate(valid)))

    for item, (dec, blocked, prov) in zip(valid, classified, strict=True):
        llm_providers_used[item.id] = prov
        if dec.retention_tier == "pending_review" or dec.importance_score is None:
            results[item.id] = dec
            diagnostics[item.id] = {
                "policy_version": settings.news_retention_policy_version,
                "winning_scale": "pending_review",
                "provider": prov,
                "decision_reasons": list(dec.decision_reasons),
            }
            continue
        eligible_for_rep.append(item)
        pre_rep_tiers[item.id] = dec.retention_tier
        scores_map[item.id] = dec.importance_score
        breakdowns_map[item.id] = dict(dec.score_breakdown)
        base_reasons_map[item.id] = list(dec.decision_reasons)
        if blocked or dec.retention_tier == "standard":
            # Respect semantic standard verdict: never promote standard via bilingual_representative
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
            "winning_scale": "semantic_v3",
            "provider": llm_providers_used[item.id],
            "score": scores_map[item.id],
            "breakdown": breakdowns_map[item.id],
            "pre_rep_tier": pre_tier,
            "post_rep_tier": final_tier,
            "decision_reasons": final_reasons,
        }

    return results, diagnostics
