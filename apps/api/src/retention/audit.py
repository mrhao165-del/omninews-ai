"""Read-only explanations and resumable archive payload synchronization."""

from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

import structlog
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue, UpdateStatus
from sqlalchemy import select, update

from src.core.config import Settings
from src.core.retention import ensure_utc, get_utc_now
from src.db.models import Article, RetentionLog, RetentionOutbox, Source
from src.db.models import ArticleRetentionDecision as Row
from src.retention.archive import Factory
from src.retention.policy import eligible
from src.retention.single_source_v2 import (
    analyze_single_source_evidence,
    compute_policy_config_hash,
    is_v2_single_source_policy,
    normalize_publisher_id,
)

log = structlog.get_logger(__name__)


async def sync_decisions(
    factory: Factory, cfg: Settings, client: AsyncQdrantClient, limit: int | None = None
) -> dict[str, int]:
    """Pending decisions double as a durable retry queue. Never recreate a collection here."""
    query = (
        select(Row, Article.chunk_count)
        .join(Article, Article.id == Row.article_id)
        .where(
            Row.sync_status == "pending", Row.policy_version == cfg.news_retention_policy_version
        )
        .order_by(Row.last_attempt_at.asc().nulls_first(), Row.evaluated_at, Row.article_id)
        .limit(limit)
    )
    async with factory() as session:
        rows = (await session.execute(query)).all()

    async def send(d: Row, chunks: int) -> bool:
        if not d.retain_until or chunks <= 0:
            return False
        selector = Filter(
            must=[FieldCondition(key="article_id", match=MatchValue(value=str(d.article_id)))]
        )
        payload = {
            "importance_score": d.importance_score,
            "retention_tier": d.retention_tier,
            "retain_until_ts": int(ensure_utc(d.retain_until).timestamp()),
            "policy_version": d.policy_version,
        }
        try:
            count = await client.count(cfg.qdrant_collection, count_filter=selector, exact=True)
            if count.count != chunks:
                return False
            reply = await client.set_payload(
                cfg.qdrant_collection, payload=payload, points=selector, wait=True
            )
            return reply.status == UpdateStatus.COMPLETED
        except Exception as exc:
            log.warning(
                "retention_sync_pending",
                article_id=str(d.article_id),
                error_type=type(exc).__name__,
            )
            return False

    completed = 0
    for start in range(0, len(rows), 8):
        batch = rows[start : start + 8]
        results = await asyncio.gather(*(send(d, n) for d, n in batch))
        async with factory.begin() as session:
            for (d, _), ok in zip(batch, results, strict=True):
                updated = await session.scalar(
                    update(Row)
                    .where(
                        Row.article_id == d.article_id,
                        Row.sync_status == "pending",
                        Row.policy_version == d.policy_version,
                        Row.evaluated_at == d.evaluated_at,
                    )
                    .values(
                        sync_status="completed" if ok else "pending", last_attempt_at=get_utc_now()
                    )
                    .returning(Row.article_id)
                )
                if updated is None:
                    # A delayed worker may have overwritten a newer payload after its ACK.
                    # Requeue only if the decision generation actually changed.
                    await session.execute(
                        update(Row)
                        .where(
                            Row.article_id == d.article_id,
                            Row.sync_status == "completed",
                            (Row.policy_version != d.policy_version)
                            | (Row.evaluated_at != d.evaluated_at),
                        )
                        .values(sync_status="pending")
                    )
                completed += int(ok and updated is not None)
    return {"attempted": len(rows), "synced": completed, "deferred": len(rows) - completed}


async def archive_report(
    factory: Factory, cfg: Settings, article_id: UUID | None = None, now: datetime | None = None
) -> dict[str, Any]:
    now = ensure_utc(now or get_utc_now())
    stmt = (
        select(Article, Source.slug, Row, eligible(now, cfg))
        .select_from(Article)
        .join(Source, Source.id == Article.source_id)
        .outerjoin(Row, Row.article_id == Article.id)
        .order_by(Article.id)
    )
    if article_id:
        stmt = stmt.where(Article.id == article_id)
    items = []
    counts: Counter[str] = Counter()
    max_pending_age_hours = 0.0
    async with factory() as session:
        async for a, slug, d, expired in await session.stream(stmt):
            pub = ensure_utc(a.published_at)
            age = now - pub
            age_hours = max(0.0, age.total_seconds() / 3600.0)
            if age > timedelta(days=7):
                counts["aged_gt_7d"] += 1
            if age <= timedelta(days=7):
                action = "active"
            elif expired:
                action = "deletion_candidate"
                counts["candidate_vectors"] += a.chunk_count
            elif (
                not d
                or not d.finalized
                or d.sync_status != "completed"
                or d.policy_version != cfg.news_retention_policy_version
                or d.retention_tier == "pending_review"
            ):
                action = "pending_review"
                if age > timedelta(days=7):
                    max_pending_age_hours = max(max_pending_age_hours, age_hours - 168.0)
            else:
                action = d.retention_tier
            counts[action] += 1
            counts["older_than_30d"] += int(age > timedelta(days=30))
            counts["near_duplicates"] += int(bool(d and "near_duplicate" in d.decision_reasons))
            counts["version_downgrade_blocked"] += int(
                bool(d and "version_downgrade_blocked" in d.decision_reasons)
            )
            size = len(a.clean_content.encode()) + a.chunk_count * 4096
            counts["text_dense_bytes_before"] += size
            if not expired:
                counts["text_dense_bytes_after"] += size
            item_entry: dict[str, Any] = {
                "article_id": str(a.id),
                "title": a.title,
                "source": slug,
                "publisher": normalize_publisher_id(slug),
                "lang": a.lang,
                "published_at": pub.isoformat(),
                "age_days": age.days,
                "cluster_id": str(a.cluster_id) if a.cluster_id else None,
                "importance_score": d.importance_score if d else None,
                "retention_tier": d.retention_tier if d else "pending_review",
                "score_breakdown": d.score_breakdown if d else {},
                "decision_reasons": d.decision_reasons if d else ["not_scored"],
                "retain_until": ensure_utc(d.retain_until).isoformat()
                if d and d.retain_until
                else None,
                "policy_version": d.policy_version if d else None,
                "sync_status": d.sync_status if d else None,
                "finalized": bool(d and d.finalized),
                "proposed_action": action,
            }
            if article_id is not None and is_v2_single_source_policy(
                cfg.news_retention_policy_version
            ):
                ss = analyze_single_source_evidence(
                    title=a.title,
                    lead_excerpt=a.lead_excerpt,
                    clean_content=a.clean_content,
                    lang=a.lang,
                    settings=cfg,
                )
                item_entry["single_source_comparison"] = {
                    "score_s": ss.total_score,
                    "breakdown_s": ss.breakdown,
                    "proposed_tier_s": ss.proposed_tier,
                    "eligible_for_upgrade": ss.eligible_for_upgrade,
                    "evidence_codes": ss.evidence_codes,
                    "block_reason": ss.block_reason,
                }
            items.append(item_entry)
    return {
        "policy_version": cfg.news_retention_policy_version,
        "config_hash": compute_policy_config_hash(cfg),
        "as_of": now.isoformat(),
        "total_articles": len(items),
        "max_pending_age_hours": round(max_pending_age_hours, 2),
        "counts": dict(counts),
        "items": items,
    }


async def mark_backfill_ready(factory: Factory, cfg: Settings) -> bool:
    """A partial write, pending_review row, pending outbox, or stale policy blocks purge."""
    version = cfg.news_retention_policy_version
    async with factory.begin() as session:
        incomplete = await session.scalar(
            select(Article.id)
            .outerjoin(Row, Row.article_id == Article.id)
            .where(
                (Row.article_id.is_(None))
                | (Row.policy_version != version)
                | (Row.retention_tier == "pending_review")
                | (Row.sync_status != "completed")
            )
            .limit(1)
        )
        if incomplete:
            return False
        pending_outbox = await session.scalar(
            select(RetentionOutbox.id).where(RetentionOutbox.status == "pending").limit(1)
        )
        if pending_outbox is not None:
            return False
        key = f"backfill:{version}"
        if not await session.scalar(select(RetentionLog.id).where(RetentionLog.checkpoint == key)):
            session.add(RetentionLog(kind="ready", checkpoint=key, policy_version=version))
    return True


async def run_scoring(
    factory: Factory,
    cfg: Settings,
    *,
    backfill: bool = False,
    qdrant_client: AsyncQdrantClient | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    from src.retention.archive import score_articles
    from src.retention.onnx_v4 import read_onnx_v4_model_kind
    from src.retention.service import NewsRetentionService
    from src.vector.qdrant_setup import inspect_qdrant_collection

    client, owned = NewsRetentionService(cfg, qdrant_client=qdrant_client)._open_qdrant()
    if not client:
        raise RuntimeError("Qdrant required for metadata sync")
    try:
        info = await inspect_qdrant_collection(client, cfg.qdrant_collection)
        if not {"article_id", "retain_until_ts", "retention_tier"}.issubset(
            info["payload_indexes"]
        ):
            raise RuntimeError("Archive payload indexes missing")
        allow_onnx = (
            backfill
            or cfg.news_retention_v4_cron_inference_enabled
            or read_onnx_v4_model_kind(cfg) == "bge_hybrid_mlp"
        )
        result = await score_articles(
            factory,
            cfg,
            backfill=backfill,
            now=now,
            allow_llm=backfill or cfg.news_retention_v3_cron_llm_enabled,
            allow_onnx=allow_onnx,
        )
        result.update(await sync_decisions(factory, cfg, client, limit=None if backfill else 500))
        async with factory.begin() as session:
            session.add(
                RetentionLog(
                    kind="sync",
                    policy_version=cfg.news_retention_policy_version,
                    totals={k: result[k] for k in ("attempted", "synced", "deferred")},
                )
            )
        if backfill:
            result["backfill_ready"] = await mark_backfill_ready(factory, cfg)
        return result
    finally:
        if owned:
            await client.close()
