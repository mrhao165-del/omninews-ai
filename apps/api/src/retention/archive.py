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
from src.retention.scoring import Candidate, Decision, score_cluster

Factory = async_sessionmaker[AsyncSession]
group_key = func.coalesce(Article.cluster_id, Article.id)


def _compute(
    articles: list[tuple[Article, str, Row | None]],
    entities: dict[UUID, set[str]],
    mentions: dict[str, list[tuple[datetime, UUID]]],
    cfg: Settings,
    now: datetime,
) -> dict[UUID, Decision]:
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
            )
        )
    result = {}
    for members in groups.values():
        result.update(score_cluster(members, cfg))
    return result


async def _score_batch(
    session: AsyncSession, groups: list[UUID], cfg: Settings, now: datetime, *, write: bool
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
        ready = data["retain_until"] is not None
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
) -> dict[str, Any]:
    if backfill and ids is not None:
        raise ValueError("Backfill must cover the whole archive")
    if not preview and not cfg.news_importance_scoring_enabled:
        raise ValueError("NEWS_IMPORTANCE_SCORING_ENABLED is disabled")
    if (
        cfg.news_retention_days != 7
        or cfg.news_important_retention_days > cfg.news_high_value_retention_days
        or cfg.news_important_score_threshold >= cfg.news_high_value_score_threshold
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
                    session, groups[start : start + 100], cfg, now, write=not preview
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
