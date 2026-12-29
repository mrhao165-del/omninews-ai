"""Compute versioned decisions by event. No LLM, remote calls or deletion during scoring."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.config import Settings
from src.core.retention import ensure_utc, get_utc_now
from src.db.models import Article, ArticleEntity, Entity, RetentionLog, Source
from src.db.models import ArticleRetentionDecision as Row
from src.ingestion.quality_gate import compute_text_simhash
from src.retention.onnx_v4 import is_v4_onnx_policy, score_cluster_onnx_v4
from src.retention.scoring import Candidate, Decision, score_cluster, score_cluster_detailed
from src.retention.semantic_v3 import is_v3_semantic_policy, score_cluster_semantic_v3
from src.retention.single_source_v2 import is_v2_single_source_policy

Factory = async_sessionmaker[AsyncSession]
group_key = func.coalesce(Article.cluster_id, Article.id)


def _compute(
    articles: list[tuple[Article, str, Row | None]],
    entities: dict[UUID, set[str]],
    mentions: dict[str, list[tuple[datetime, UUID]]],
    cfg: Settings,
    now: datetime,
) -> dict[UUID, Decision]:
    use_v2 = is_v2_single_source_policy(cfg.news_retention_policy_version)
    groups: dict[UUID, list[Candidate]] = defaultdict(list)
    for a, slug, old in articles:
        published = ensure_utc(a.published_at)
        end = min(now, published + timedelta(days=7))
        start = end - timedelta(days=7)
        names = frozenset(entities.get(a.id, ()))
        relevant = frozenset(
            name
            for name in names
            if len({cid for at, cid in mentions[name] if start <= at <= end}) >= 3
        )
        locked = (
            old.retention_tier
            if old and old.finalized and old.policy_version == cfg.news_retention_policy_version
            else None
        )
        clustering_ok = (a.cluster_id is not None and a.chunk_count > 0) if use_v2 else True
        groups[a.cluster_id or a.id].append(
            Candidate(
                a.id,
                published,
                a.lang,
                slug,
                a.title,
                a.lead_excerpt,
                a.clean_content,
                a.event_embedding,
                names,
                relevant,
                compute_text_simhash(a.clean_content),
                locked,
                cluster_id=a.cluster_id,
                clustering_verified=clustering_ok,
            )
        )
    result: dict[UUID, Decision] = {}
    for members in groups.values():
        if not use_v2 or len(members) <= 1:
            result.update(score_cluster(members, cfg))
            continue
        # Enforce causal day-7 context under v2: when a cluster spans beyond an article's
        # day-7 decision cutoff T, evaluate that article only against peers existing at <= T.
        max_pub = max(m.published_at for m in members)
        min_cutoff = min(min(now, m.published_at + timedelta(days=7)) for m in members)
        if max_pub <= min_cutoff:
            result.update(score_cluster(members, cfg))
        else:
            for target in members:
                cutoff_t = min(now, target.published_at + timedelta(days=7))
                causal_peers = [m for m in members if m.published_at <= cutoff_t]
                scored_causal = score_cluster(causal_peers, cfg)
                result[target.id] = scored_causal[target.id]
    return result


def _compute_detailed(
    articles: list[tuple[Article, str, Row | None]],
    entities: dict[UUID, set[str]],
    mentions: dict[str, list[tuple[datetime, UUID]]],
    cfg: Settings,
    now: datetime,
) -> tuple[dict[UUID, Decision], dict[UUID, dict[str, Any]]]:
    use_v2 = is_v2_single_source_policy(cfg.news_retention_policy_version)
    groups: dict[UUID, list[Candidate]] = defaultdict(list)
    for a, slug, old in articles:
        published = ensure_utc(a.published_at)
        end = min(now, published + timedelta(days=7))
        start = end - timedelta(days=7)
        names = frozenset(entities.get(a.id, ()))
        relevant = frozenset(
            name
            for name in names
            if len({cid for at, cid in mentions[name] if start <= at <= end}) >= 3
        )
        locked = (
            old.retention_tier
            if old and old.finalized and old.policy_version == cfg.news_retention_policy_version
            else None
        )
        clustering_ok = (a.cluster_id is not None and a.chunk_count > 0) if use_v2 else True
        groups[a.cluster_id or a.id].append(
            Candidate(
                a.id,
                published,
                a.lang,
                slug,
                a.title,
                a.lead_excerpt,
                a.clean_content,
                a.event_embedding,
                names,
                relevant,
                compute_text_simhash(a.clean_content),
                locked,
                cluster_id=a.cluster_id,
                clustering_verified=clustering_ok,
            )
        )
    decisions: dict[UUID, Decision] = {}
    diagnostics: dict[UUID, dict[str, Any]] = {}
    for members in groups.values():
        d_map, diag_map = score_cluster_detailed(members, cfg)
        decisions.update(d_map)
        diagnostics.update(diag_map)
    return decisions, diagnostics


async def _compute_semantic_v3(
    articles: list[tuple[Article, str, Row | None]],
    entities: dict[UUID, set[str]],
    mentions: dict[str, list[tuple[datetime, UUID]]],
    cfg: Settings,
    now: datetime,
    *,
    allow_llm: bool,
    llm_router: Any = None,
) -> dict[UUID, Decision]:
    groups: dict[UUID, list[Candidate]] = defaultdict(list)
    cached: dict[UUID, Decision] = {}
    for a, slug, old in articles:
        published = ensure_utc(a.published_at)
        end = min(now, published + timedelta(days=7))
        start = end - timedelta(days=7)
        names = frozenset(entities.get(a.id, ()))
        relevant = frozenset(
            name
            for name in names
            if len({cid for at, cid in mentions[name] if start <= at <= end}) >= 3
        )
        same_ver = old is not None and old.policy_version == cfg.news_retention_policy_version
        locked = old.retention_tier if (same_ver and old is not None and old.finalized) else None
        if (
            same_ver
            and old is not None
            and old.importance_score is not None
            and old.retention_tier in {"standard", "important", "high_value"}
            and old.retain_until is not None
        ):
            cached[a.id] = Decision(
                importance_score=int(old.importance_score),
                retention_tier=str(old.retention_tier),
                score_breakdown=dict(old.score_breakdown or {}),
                decision_reasons=list(old.decision_reasons or []),
                retain_until=ensure_utc(old.retain_until),
                is_cluster_representative=bool(old.is_cluster_representative),
            )
        clustering_ok = a.cluster_id is not None and a.chunk_count > 0
        groups[a.cluster_id or a.id].append(
            Candidate(
                a.id,
                published,
                a.lang,
                slug,
                a.title,
                a.lead_excerpt,
                a.clean_content,
                a.event_embedding,
                names,
                relevant,
                compute_text_simhash(a.clean_content),
                locked,
                cluster_id=a.cluster_id,
                clustering_verified=clustering_ok,
            )
        )

    sem = asyncio.Semaphore(cfg.news_retention_v3_llm_concurrency)
    result: dict[UUID, Decision] = {}
    for members in groups.values():
        d_map, _ = await score_cluster_semantic_v3(
            members,
            cfg,
            router=llm_router,
            cached_decisions=cached,
            allow_llm=allow_llm,
            semaphore=sem,
        )
        result.update(d_map)
    return result


async def _compute_onnx_v4(
    articles: list[tuple[Article, str, Row | None]],
    entities: dict[UUID, set[str]],
    mentions: dict[str, list[tuple[datetime, UUID]]],
    cfg: Settings,
    now: datetime,
    *,
    allow_inference: bool = True,
) -> dict[UUID, Decision]:
    groups: dict[UUID, list[Candidate]] = defaultdict(list)
    cached: dict[UUID, Decision] = {}
    for a, slug, old in articles:
        published = ensure_utc(a.published_at)
        end = min(now, published + timedelta(days=7))
        start = end - timedelta(days=7)
        names = frozenset(entities.get(a.id, ()))
        relevant = frozenset(
            name
            for name in names
            if len({cid for at, cid in mentions[name] if start <= at <= end}) >= 3
        )
        same_ver = old is not None and old.policy_version == cfg.news_retention_policy_version
        locked = old.retention_tier if (same_ver and old is not None and old.finalized) else None
        if (
            same_ver
            and old is not None
            and old.importance_score is not None
            and old.retention_tier in {"standard", "important", "high_value"}
            and old.retain_until is not None
        ):
            cached[a.id] = Decision(
                importance_score=int(old.importance_score),
                retention_tier=str(old.retention_tier),
                score_breakdown=dict(old.score_breakdown or {}),
                decision_reasons=list(old.decision_reasons or []),
                retain_until=ensure_utc(old.retain_until),
                is_cluster_representative=bool(old.is_cluster_representative),
            )
        clustering_ok = a.cluster_id is not None and a.chunk_count > 0
        groups[a.cluster_id or a.id].append(
            Candidate(
                a.id,
                published,
                a.lang,
                slug,
                a.title,
                a.lead_excerpt,
                a.clean_content,
                a.event_embedding,
                names,
                relevant,
                compute_text_simhash(a.clean_content),
                locked,
                cluster_id=a.cluster_id,
                clustering_verified=clustering_ok,
            )
        )
    result: dict[UUID, Decision] = {}
    for members in groups.values():
        d_map, _ = await score_cluster_onnx_v4(
            members,
            cfg,
            cached_decisions=cached,
            allow_inference=allow_inference,
        )
        result.update(d_map)
    return result


async def _score_batch(
    session: AsyncSession,
    groups: list[UUID],
    cfg: Settings,
    now: datetime,
    *,
    write: bool,
    allow_llm: bool = False,
    allow_onnx: bool = True,
    llm_router: Any = None,
) -> list[dict[str, Any]]:
    stmt = (
        select(Article, Source.slug, Row)
        .join(Source, Source.id == Article.source_id)
        .outerjoin(Row, Row.article_id == Article.id)
        .where(group_key.in_(groups))
        .order_by(Article.id)
    )
    if write:
        stmt = stmt.with_for_update(of=Article)
    articles: list[tuple[Article, str, Row | None]] = [
        (a, slug, old) for a, slug, old in await session.execute(stmt)
    ]
    entities: dict[UUID, set[str]] = defaultdict(set)
    for aid, name in await session.execute(
        select(ArticleEntity.article_id, Entity.normalized_key)
        .join(Entity, Entity.id == ArticleEntity.entity_id)
        .where(ArticleEntity.article_id.in_([a.id for a, _, _ in articles]))
    ):
        entities[aid].add(name)
    mentions: dict[str, list[tuple[datetime, UUID]]] = defaultdict(list)
    if entities:
        names = set().union(*entities.values())
        for name, at, cid in await session.execute(
            select(Entity.normalized_key, Article.published_at, Article.cluster_id)
            .select_from(Article)
            .join(ArticleEntity, ArticleEntity.article_id == Article.id)
            .join(Entity, Entity.id == ArticleEntity.entity_id)
            .where(
                Entity.normalized_key.in_(names),
                Article.cluster_id.is_not(None),
                Article.published_at
                >= min(ensure_utc(a.published_at) for a, _, _ in articles) - timedelta(days=7),
            )
        ):
            if cid is not None:
                mentions[name].append((ensure_utc(at), cid))
    if is_v4_onnx_policy(cfg.news_retention_policy_version):
        scores = await _compute_onnx_v4(
            articles,
            entities,
            mentions,
            cfg,
            now,
            allow_inference=allow_onnx,
        )
    elif is_v3_semantic_policy(cfg.news_retention_policy_version):
        scores = await _compute_semantic_v3(
            articles,
            entities,
            mentions,
            cfg,
            now,
            allow_llm=allow_llm,
            llm_router=llm_router,
        )
    else:
        scores = await asyncio.to_thread(_compute, articles, entities, mentions, cfg, now)
    results = []
    for a, slug, old in articles:
        if old and old.finalized and old.policy_version == cfg.news_retention_policy_version:
            if not write:
                results.append(
                    {
                        "article_id": str(a.id),
                        "published_at": ensure_utc(a.published_at).isoformat(),
                        "title": a.title,
                        "source": slug,
                        **{k: getattr(old, k) for k in Decision.__dataclass_fields__},
                    }
                )
            continue
        data = asdict(scores[a.id])

        # Section 3.2.5: Block shortening an active protected deadline when switching versions.
        if (
            old is not None
            and old.policy_version != cfg.news_retention_policy_version
            and old.retain_until is not None
            and ensure_utc(old.retain_until) > now
            and old.retention_tier in {"important", "high_value"}
        ):
            old_until = ensure_utc(old.retain_until)
            new_until = data["retain_until"]
            if new_until is None or ensure_utc(new_until) < old_until:
                proposed_tier = str(data["retention_tier"])
                reasons = list(data["decision_reasons"])
                reasons.extend(
                    [
                        "version_downgrade_blocked",
                        f"prev_version:{old.policy_version}",
                        f"prev_tier:{old.retention_tier}",
                        f"proposed_tier:{proposed_tier}",
                    ]
                )
                data = {
                    "importance_score": None,
                    "retention_tier": "pending_review",
                    "score_breakdown": {},
                    "decision_reasons": reasons,
                    "retain_until": old_until,
                    "is_cluster_representative": True,
                }

        ready = data["retain_until"] is not None and data["retention_tier"] != "pending_review"
        finalized = ready and ensure_utc(a.published_at) <= now - timedelta(days=7)
        if write:
            row = old or Row(article_id=a.id)
            for key, value in data.items():
                setattr(row, key, value)
            row.policy_version = cfg.news_retention_policy_version
            row.finalized = finalized
            row.evaluated_at = now
            row.sync_status = "pending" if ready else "blocked"
            session.add(row)
        results.append(
            {
                "article_id": str(a.id),
                "published_at": ensure_utc(a.published_at).isoformat(),
                "title": a.title,
                "source": slug,
                **data,
            }
        )
    return results


async def score_articles(
    factory: Factory,
    cfg: Settings,
    *,
    backfill: bool = False,
    preview: bool = False,
    now: datetime | None = None,
    ids: list[UUID] | None = None,
    allow_llm: bool = False,
    allow_onnx: bool = True,
    llm_router: Any = None,
) -> dict[str, Any]:
    if backfill and ids is not None:
        raise ValueError("Backfill must cover the whole archive")
    if not preview and not cfg.news_importance_scoring_enabled:
        raise ValueError("NEWS_IMPORTANCE_SCORING_ENABLED is disabled")
    if (
        cfg.news_retention_days != 7
        or cfg.news_important_retention_days > cfg.news_high_value_retention_days
        or cfg.news_important_score_threshold >= cfg.news_high_value_score_threshold
        or cfg.news_single_source_important_threshold >= cfg.news_single_source_high_value_threshold
    ):
        raise ValueError("Inconsistent archive policy")
    now = ensure_utc(now or get_utc_now())
    version = cfg.news_retention_policy_version
    stmt = select(group_key).select_from(Article).outerjoin(Row, Row.article_id == Article.id)
    if ids is not None:
        stmt = stmt.where(Article.id.in_(ids))
    elif not backfill:
        stmt = stmt.where(
            or_(
                Row.article_id.is_(None),
                Row.policy_version != version,
                (Row.finalized.is_(False))
                & (Article.published_at <= now - timedelta(days=7))
                & (Row.retention_tier != "pending_review"),
                (Row.retention_tier == "pending_review") & (Article.event_embedding.is_not(None)),
            )
        )
    async with factory() as session:
        groups = list(await session.scalars(stmt.distinct().order_by(group_key)))
    items = []
    for start in range(0, len(groups), 100):
        async with factory.begin() as session:
            items.extend(
                await _score_batch(
                    session,
                    groups[start : start + 100],
                    cfg,
                    now,
                    write=not preview,
                    allow_llm=allow_llm,
                    allow_onnx=allow_onnx,
                    llm_router=llm_router,
                )
            )
    if not preview:
        async with factory.begin() as session:
            session.add(
                RetentionLog(
                    kind="backfill" if backfill else "incremental",
                    policy_version=version,
                    totals={"evaluated": len(items), "groups": len(groups)},
                )
            )
    return {"policy_version": version, "evaluated": len(items), "items": items if preview else []}
