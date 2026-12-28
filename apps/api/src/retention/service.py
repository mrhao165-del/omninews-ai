"""7-day rolling news retention service using Transactional Outbox (PostgreSQL -> Qdrant)."""

from __future__ import annotations

import time
from collections import Counter
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

import numpy as np
import structlog
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, UpdateStatus
from sqlalchemy import delete, exists, func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.config import Settings, get_settings
from src.core.read_cache import invalidate_read_caches
from src.core.retention import compute_retention_cutoff, ensure_utc, get_utc_now
from src.db.models import (
    Article,
    ArticleEntity,
    Entity,
    EventCluster,
    RetentionLog,
    RetentionOutbox,
)
from src.db.models import ArticleRetentionDecision as Decision
from src.nlp.clustering import _l2_normalize
from src.nlp.enrichment import decode_embedding_bytes, encode_embedding_bytes
from src.nlp.schemas import ExtractedEntity
from src.nlp.title_translator import build_vietnamese_cluster_title
from src.retention.policy import deletion_allowed, eligible
from src.retention.schemas import (
    RetentionAuditReport,
    RetentionDryRunReport,
    RetentionRunReport,
)

logger = structlog.get_logger(__name__)
PG_RETENTION_XACT_LOCK_KEY = 738291077
_MAX_ERROR_CHARS = 280
_OUTBOX_PRUNE_COMPLETED_DAYS = 14


def _iso_utc(dt: datetime) -> str:
    return ensure_utc(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def _recompute_centroid_bytes(remaining_articles: list[Article], fallback: bytes) -> bytes:
    """Recompute L2-normalized centroid from surviving articles' 1024-d float32 event embeddings."""
    vecs: list[np.ndarray] = []
    for art in remaining_articles:
        raw = art.event_embedding
        if raw is not None and len(raw) == 4096:
            vecs.append(_l2_normalize(decode_embedding_bytes(raw)))
    if not vecs:
        return fallback
    mean_vec = np.mean(np.stack(vecs, axis=0), axis=0)
    normalized = _l2_normalize(mean_vec)
    return encode_embedding_bytes(normalized.tolist())


def _select_primary_topic(remaining_articles: list[Article]) -> str:
    """Pick the most common topic among surviving articles (tie-broken by earliest article)."""
    counts = Counter(art.topic for art in remaining_articles)
    best_topic = remaining_articles[0].topic
    best_cnt = -1
    for art in remaining_articles:
        cnt = counts[art.topic]
        if cnt > best_cnt:
            best_cnt = cnt
            best_topic = art.topic
    return best_topic


class NewsRetentionService:
    """Safely purges articles older than 7 days from PostgreSQL & Qdrant via transactional outbox.

    Guarantees:
    - Zero deletes and zero outbox writes when ``NEWS_RETENTION_DELETE_ENABLED`` is false.
    - Batches capped at ``<= news_retention_batch_size`` (default 100) per PG transaction.
    - Transaction-scoped ``pg_try_advisory_xact_lock`` (safe on Supavisor :6543).
    - PostgreSQL commits BEFORE Qdrant deletion; failed Qdrant calls remain ``pending`` in
      ``retention_outbox`` and retry idempotently on subsequent runs.
    - Empty clusters are deleted; surviving clusters preserve their ID and recompute counts,
      sentiment, topic, timestamps, title/summary, and L2-normalized centroid without reclustering.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        qdrant_client: AsyncQdrantClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._external_qdrant = qdrant_client

    def _open_qdrant(self) -> tuple[AsyncQdrantClient | None, bool]:
        if self._external_qdrant is not None:
            return self._external_qdrant, False
        if not self.settings.qdrant_url.strip():
            return None, False
        client = AsyncQdrantClient(
            url=self.settings.qdrant_url,
            api_key=self.settings.qdrant_api_key or None,
            timeout=15,
            check_compatibility=False,
        )
        return client, True

    async def _count_expired_qdrant_points(
        self,
        qdrant: AsyncQdrantClient | None,
        ids: list[UUID],
    ) -> tuple[int, str | None]:
        if qdrant is None:
            return 0, "Qdrant client unavailable (QDRANT_URL is not configured)"
        try:
            if not await qdrant.collection_exists(collection_name=self.settings.qdrant_collection):
                return 0, f"Qdrant collection '{self.settings.qdrant_collection}' does not exist"
            count = 0
            for start in range(0, len(ids), 100):
                res = await qdrant.count(
                    collection_name=self.settings.qdrant_collection,
                    count_filter=Filter(
                        must=[
                            FieldCondition(
                                key="article_id",
                                match=MatchAny(any=[str(uid) for uid in ids[start : start + 100]]),
                            )
                        ]
                    ),
                    exact=True,
                )
                count += int(res.count)
            return count, None
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_CHARS]
            logger.warning("retention_qdrant_count_failed", error=err_msg)
            return 0, f"Qdrant count failed: {err_msg}"

    async def dry_run(
        self,
        session: AsyncSession,
        *,
        now_utc: datetime | None = None,
    ) -> RetentionDryRunReport:
        """Compute exact impact preview with ZERO database or Qdrant writes."""
        now = ensure_utc(now_utc) if now_utc is not None else get_utc_now()
        days = self.settings.news_retention_days
        cutoff = compute_retention_cutoff(now, retention_days=days)

        expired_rows = (
            await session.execute(
                select(Article.id, Article.cluster_id).where(eligible(now, self.settings))
            )
        ).all()
        expired_ids = [r[0] for r in expired_rows]
        affected_cids = {r[1] for r in expired_rows if r[1] is not None}

        clusters_to_delete = 0
        clusters_to_update = 0
        if affected_cids:
            surviving_cids = set(
                (
                    await session.scalars(
                        select(Article.cluster_id)
                        .where(
                            Article.cluster_id.in_(affected_cids),
                            ~eligible(now, self.settings),
                        )
                        .distinct()
                    )
                ).all()
            )
            clusters_to_update = len(surviving_cids)
            clusters_to_delete = len(affected_cids) - len(surviving_cids)

        entities_to_prune = 0
        if expired_ids:
            candidate_eids = set(
                (
                    await session.scalars(
                        select(ArticleEntity.entity_id)
                        .where(ArticleEntity.article_id.in_(expired_ids))
                        .distinct()
                    )
                ).all()
            )
            if candidate_eids:
                still_used_eids = set(
                    (
                        await session.scalars(
                            select(ArticleEntity.entity_id)
                            .join(Article, Article.id == ArticleEntity.article_id)
                            .where(
                                ArticleEntity.entity_id.in_(candidate_eids),
                                ~eligible(now, self.settings),
                            )
                            .distinct()
                        )
                    ).all()
                )
                entities_to_prune = len(candidate_eids - still_used_eids)

        pending_outbox = int(
            (
                await session.scalar(
                    select(func.count(RetentionOutbox.id)).where(
                        RetentionOutbox.status == "pending"
                    )
                )
            )
            or 0
        )

        qdrant, own_qdrant = self._open_qdrant()
        try:
            expired_qdrant, qdrant_error = await self._count_expired_qdrant_points(
                qdrant, expired_ids
            )
        finally:
            if own_qdrant and qdrant is not None:
                await qdrant.close()

        return RetentionDryRunReport(
            now_utc=_iso_utc(now),
            cutoff_utc=_iso_utc(cutoff),
            retention_days=days,
            delete_enabled=deletion_allowed(self.settings),
            expired_articles=len(expired_ids),
            qdrant_verified=qdrant_error is None,
            clusters_to_delete=clusters_to_delete,
            clusters_to_update=clusters_to_update,
            entities_to_prune=entities_to_prune,
            pending_outbox_rows=pending_outbox,
            expired_qdrant_points=expired_qdrant,
        )

    async def apply(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        now_utc: datetime | None = None,
        max_runtime_sec: float = 240.0,
    ) -> RetentionRunReport:
        """Delete expired articles in safe transactional batches and sync Qdrant via outbox."""
        t0 = time.monotonic()
        now = ensure_utc(now_utc) if now_utc is not None else get_utc_now()
        days = self.settings.news_retention_days
        cutoff = compute_retention_cutoff(now, retention_days=days)
        batch_size = min(100, max(1, int(self.settings.news_retention_batch_size)))

        report = RetentionRunReport(
            now_utc=_iso_utc(now),
            cutoff_utc=_iso_utc(cutoff),
            retention_days=days,
            delete_enabled=deletion_allowed(self.settings),
        )

        # Independent shadow-mode latch (Spec 10 Section 6.1): NEVER delete or drain outbox!
        if self.settings.news_retention_shadow_mode:
            err = "SHADOW_MODE_ACTIVE: physical deletion and outbox draining are strictly blocked"
            report.noop_reason = err
            if self.settings.news_retention_delete_enabled:
                report.errors.append(
                    "SHADOW_MODE_MISCONFIGURED: NEWS_RETENTION_DELETE_ENABLED is true "
                    "while NEWS_RETENTION_SHADOW_MODE is true"
                )
            report.duration_ms = round((time.monotonic() - t0) * 1000.0, 2)
            logger.warning(
                "news_retention_apply_blocked_by_shadow_mode",
                delete_flag=self.settings.news_retention_delete_enabled,
            )
            return report

        # Hard safety latch (A-T19): zero DB/outbox/Qdrant mutations when flag is off!
        if not self.settings.news_retention_delete_enabled:
            report.noop_reason = "NEWS_RETENTION_DELETE_ENABLED is false"
            report.duration_ms = round((time.monotonic() - t0) * 1000.0, 2)
            return report

        if not deletion_allowed(self.settings):
            report.noop_reason = "Scoring and intelligent retention must both be enabled"
            return report
        version = self.settings.news_retention_policy_version
        async with session_factory() as session:
            ready = await session.scalar(
                select(RetentionLog.id).where(RetentionLog.checkpoint == f"backfill:{version}")
            )
            if ready is None:
                report.noop_reason = "Backfill required for active policy"
                return report
        if self.settings.news_retention_trial_mode:
            batch_size = min(batch_size, 20)

        qdrant, own_qdrant = self._open_qdrant()
        if qdrant is None:
            err_msg = "Qdrant client unavailable (QDRANT_URL is not configured)"
            report.errors.append(err_msg)
            async with session_factory() as session:
                report.outbox_remaining_pending = int(
                    (
                        await session.scalar(
                            select(func.count(RetentionOutbox.id)).where(
                                RetentionOutbox.status == "pending"
                            )
                        )
                    )
                    or 0
                )
            report.duration_ms = round((time.monotonic() - t0) * 1000.0, 2)
            logger.error("news_retention_qdrant_unavailable", error=err_msg)
            return report

        try:
            # 1. Drain any previously pending outbox items first (idempotent retry)
            retried_ok, retry_errors = await self._drain_pending_outbox(
                session_factory,
                qdrant=qdrant,
                batch_size=batch_size,
                now=now,
                t0=t0,
                max_runtime_sec=max_runtime_sec,
            )
            report.outbox_retried_completed += retried_ok
            report.outbox_completed += retried_ok
            report.errors.extend(retry_errors)

            # 2. Delete expired PostgreSQL articles in <= 100-row transactions
            while not report.errors:
                if (time.monotonic() - t0) >= max_runtime_sec:
                    report.budget_exhausted = True
                    break

                batch_outcome = await self._delete_one_pg_batch(
                    session_factory,
                    cutoff=cutoff,
                    now=now,
                    batch_size=batch_size,
                )
                if batch_outcome["locked_out"]:
                    report.skipped_lock_busy = True
                    break

                deleted_ids: list[UUID] = batch_outcome["deleted_ids"]
                if not deleted_ids:
                    break

                report.batches_processed += 1
                report.articles_deleted += len(deleted_ids)
                report.clusters_deleted += int(batch_outcome["clusters_deleted"])
                report.clusters_updated += int(batch_outcome["clusters_updated"])
                report.entities_pruned += int(batch_outcome["entities_pruned"])
                report.outbox_enqueued += len(deleted_ids)

                # PostgreSQL transaction is ALREADY committed; now delete Qdrant chunks!
                ok, q_err = await self._delete_qdrant_for_article_ids(
                    session_factory,
                    qdrant=qdrant,
                    article_ids=deleted_ids,
                    now=now,
                )
                if ok:
                    report.outbox_completed += len(deleted_ids)
                elif q_err:
                    report.errors.append(q_err)
                    break
                if self.settings.news_retention_trial_mode:
                    break

            # Never sweep by age: older vectors may be protected archive members.
            # 4. Compact ancient completed outbox rows (>14d old) and count remaining pending
            async with session_factory() as session:
                prune_before = now - timedelta(days=_OUTBOX_PRUNE_COMPLETED_DAYS)
                await session.execute(
                    delete(RetentionOutbox).where(
                        RetentionOutbox.status == "completed",
                        RetentionOutbox.completed_at.is_not(None),
                        RetentionOutbox.completed_at < prune_before,
                    )
                )
                pending_left = int(
                    (
                        await session.scalar(
                            select(func.count(RetentionOutbox.id)).where(
                                RetentionOutbox.status == "pending"
                            )
                        )
                    )
                    or 0
                )
                session.add(
                    RetentionLog(
                        kind="cleanup",
                        policy_version=version,
                        totals={
                            "deleted": report.articles_deleted,
                            "pending": pending_left,
                            "errors": len(report.errors),
                        },
                    )
                )
                await session.commit()
                report.qdrant_reconciled = not (
                    pending_left
                    or report.errors
                    or report.budget_exhausted
                    or report.skipped_lock_busy
                )
                report.outbox_remaining_pending = pending_left

        finally:
            if own_qdrant and qdrant is not None:
                await qdrant.close()

        if report.articles_deleted > 0 or report.clusters_deleted > 0:
            invalidate_read_caches()

        report.duration_ms = round((time.monotonic() - t0) * 1000.0, 2)
        logger.info(
            "news_retention_apply_finished",
            articles_deleted=report.articles_deleted,
            clusters_deleted=report.clusters_deleted,
            clusters_updated=report.clusters_updated,
            entities_pruned=report.entities_pruned,
            outbox_pending=report.outbox_remaining_pending,
            duration_ms=report.duration_ms,
        )
        return report

    async def _delete_one_pg_batch(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        cutoff: datetime,
        now: datetime,
        batch_size: int,
    ) -> dict[str, Any]:
        """Delete <= batch_size expired articles, write outbox, and recalculate clusters."""
        async with session_factory() as session:
            async with session.begin():
                dialect = session.bind.dialect.name if session.bind is not None else "postgresql"
                if dialect == "postgresql":
                    acquired = bool(
                        await session.scalar(
                            text("SELECT pg_try_advisory_xact_lock(:key)").bindparams(
                                key=PG_RETENTION_XACT_LOCK_KEY
                            )
                        )
                    )
                    if not acquired:
                        return {
                            "locked_out": True,
                            "deleted_ids": [],
                            "clusters_deleted": 0,
                            "clusters_updated": 0,
                            "entities_pruned": 0,
                        }

                trial_key = f"trial:{self.settings.news_retention_policy_version}"
                if self.settings.news_retention_trial_mode and await session.scalar(
                    select(RetentionLog.id).where(RetentionLog.checkpoint == trial_key)
                ):
                    return {"locked_out": False, "deleted_ids": []}
                art_stmt = (
                    select(Article)
                    .where(eligible(now, self.settings))
                    .order_by(Article.id.asc())
                    .limit(batch_size)
                )
                if dialect == "postgresql":
                    art_stmt = art_stmt.with_for_update(skip_locked=True)

                expired_articles = list((await session.scalars(art_stmt)).all())
                if not expired_articles:
                    return {
                        "locked_out": False,
                        "deleted_ids": [],
                        "clusters_deleted": 0,
                        "clusters_updated": 0,
                        "entities_pruned": 0,
                    }

                batch_ids = [a.id for a in expired_articles]
                # Lock decisions in the same order as the scoring writer, then recheck.
                await session.execute(
                    select(Decision.article_id)
                    .where(Decision.article_id.in_(batch_ids))
                    .order_by(Decision.article_id)
                    .with_for_update()
                )
                verified = set(
                    await session.scalars(
                        select(Article.id).where(
                            Article.id.in_(batch_ids), eligible(now, self.settings)
                        )
                    )
                )
                if verified != set(batch_ids):
                    return {"locked_out": True, "deleted_ids": []}
                if self.settings.news_retention_trial_mode:
                    session.add(
                        RetentionLog(
                            kind="trial",
                            policy_version=self.settings.news_retention_policy_version,
                            checkpoint=trial_key,
                            totals={"deleted": len(batch_ids)},
                        )
                    )
                affected_cids = sorted({a.cluster_id for a in expired_articles if a.cluster_id})

                candidate_eids = list(
                    (
                        await session.scalars(
                            select(ArticleEntity.entity_id)
                            .where(ArticleEntity.article_id.in_(batch_ids))
                            .distinct()
                        )
                    ).all()
                )

                # Lock affected EventClusters in deterministic UUID order before mutating
                locked_clusters: dict[UUID, EventCluster] = {}
                if affected_cids:
                    cl_stmt = (
                        select(EventCluster)
                        .where(EventCluster.id.in_(affected_cids))
                        .order_by(EventCluster.id.asc())
                    )
                    if dialect == "postgresql":
                        cl_stmt = cl_stmt.with_for_update()
                    for cl in (await session.scalars(cl_stmt)).all():
                        locked_clusters[cl.id] = cl

                # Enqueue article_ids into retention_outbox inside the SAME PG transaction
                outbox_rows = [
                    {
                        "article_id": aid,
                        "status": "pending",
                        "attempt_count": 0,
                        "created_at": now,
                        "updated_at": now,
                        "completed_at": None,
                        "last_error": None,
                    }
                    for aid in batch_ids
                ]
                if dialect == "sqlite":
                    s_ins = sqlite_insert(RetentionOutbox).values(outbox_rows)
                    s_ins = s_ins.on_conflict_do_update(
                        index_elements=["article_id"],
                        set_={
                            "status": "pending",
                            "updated_at": now,
                            "completed_at": None,
                        },
                    )
                    await session.execute(s_ins)
                else:
                    p_ins = pg_insert(RetentionOutbox).values(outbox_rows)
                    p_ins = p_ins.on_conflict_do_update(
                        index_elements=["article_id"],
                        set_={
                            "status": "pending",
                            "updated_at": now,
                            "completed_at": None,
                        },
                    )
                    await session.execute(p_ins)

                # Explicit ArticleEntity cleanup ensures portability on SQLite (PG also cascades)
                if dialect == "sqlite":
                    await session.execute(
                        delete(ArticleEntity).where(ArticleEntity.article_id.in_(batch_ids))
                    )

                await session.execute(delete(Decision).where(Decision.article_id.in_(batch_ids)))
                await session.execute(delete(Article).where(Article.id.in_(batch_ids)))
                await session.flush()

                entities_pruned = 0
                if candidate_eids:
                    ent_res = await session.execute(
                        delete(Entity).where(
                            Entity.id.in_(candidate_eids),
                            ~exists(select(1).where(ArticleEntity.entity_id == Entity.id)),
                        )
                    )
                    entities_pruned = int(getattr(ent_res, "rowcount", 0) or 0)

                clusters_deleted = 0
                clusters_updated = 0
                if locked_clusters:
                    rem_articles = list(
                        (
                            await session.scalars(
                                select(Article)
                                .where(
                                    Article.cluster_id.in_(list(locked_clusters.keys())),
                                )
                                .order_by(Article.published_at.asc(), Article.id.asc())
                            )
                        ).all()
                    )
                    rem_by_cluster: dict[UUID, list[Article]] = {cid: [] for cid in locked_clusters}
                    for rem_a in rem_articles:
                        if rem_a.cluster_id is not None and rem_a.cluster_id in rem_by_cluster:
                            rem_by_cluster[rem_a.cluster_id].append(rem_a)

                    # Preload entities for surviving articles so EN-only titles localize cleanly
                    rem_ids = [a.id for a in rem_articles]
                    rem_ents_by_art: dict[UUID, list[ExtractedEntity]] = {
                        aid: [] for aid in rem_ids
                    }
                    if rem_ids:
                        ent_rows = (
                            await session.execute(
                                select(
                                    ArticleEntity.article_id,
                                    ArticleEntity.mention_text,
                                    ArticleEntity.confidence,
                                    Entity.canonical_name,
                                    Entity.normalized_key,
                                    Entity.entity_type,
                                )
                                .join(Entity, Entity.id == ArticleEntity.entity_id)
                                .where(ArticleEntity.article_id.in_(rem_ids))
                            )
                        ).all()
                        for aid, mention, conf, cname, nkey, etype in ent_rows:
                            rem_ents_by_art[aid].append(
                                ExtractedEntity(
                                    mention_text=str(mention),
                                    canonical_name=str(cname),
                                    normalized_key=str(nkey),
                                    entity_type=etype,
                                    confidence=float(conf),
                                    is_curated=True,
                                )
                            )

                    for cid, cluster_obj in locked_clusters.items():
                        rem = rem_by_cluster.get(cid, [])
                        if not rem:
                            await session.delete(cluster_obj)
                            clusters_deleted += 1
                            continue

                        vi_rem = [a for a in rem if a.lang == "vi"]
                        en_rem = [a for a in rem if a.lang == "en"]
                        cluster_obj.vi_article_count = len(vi_rem)
                        cluster_obj.en_article_count = len(en_rem)
                        cluster_obj.sentiment_pos_count = sum(
                            1 for a in rem if a.sentiment_label == "positive"
                        )
                        cluster_obj.sentiment_neu_count = sum(
                            1 for a in rem if a.sentiment_label == "neutral"
                        )
                        cluster_obj.sentiment_neg_count = sum(
                            1 for a in rem if a.sentiment_label == "negative"
                        )
                        pub_dts = [ensure_utc(a.published_at) for a in rem]
                        cluster_obj.first_seen_at = min(pub_dts)
                        cluster_obj.last_updated_at = max(pub_dts)
                        cluster_obj.primary_topic = _select_primary_topic(rem)

                        if vi_rem:
                            lead_vi = vi_rem[0]
                            cluster_obj.canonical_title_vi = build_vietnamese_cluster_title(
                                lead_vi.title, "vi"
                            )
                            cluster_obj.summary_vi = (
                                lead_vi.lead_excerpt.strip()[:500] if lead_vi.lead_excerpt else None
                            )
                        else:
                            lead_en = en_rem[0] if en_rem else rem[0]
                            cluster_obj.canonical_title_vi = build_vietnamese_cluster_title(
                                lead_en.title,
                                lead_en.lang,
                                rem_ents_by_art.get(lead_en.id),
                            )
                            cluster_obj.summary_vi = None

                        cluster_obj.centroid_embedding = _recompute_centroid_bytes(
                            rem, cluster_obj.centroid_embedding
                        )
                        clusters_updated += 1

            return {
                "locked_out": False,
                "deleted_ids": batch_ids,
                "clusters_deleted": clusters_deleted,
                "clusters_updated": clusters_updated,
                "entities_pruned": entities_pruned,
            }

    async def _delete_qdrant_for_article_ids(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        qdrant: AsyncQdrantClient | None,
        article_ids: list[UUID],
        now: datetime,
    ) -> tuple[bool, str | None]:
        """Delete Qdrant points for committed PG article_ids and update outbox status.

        Fail-closed guarantee: outbox rows are marked ``completed`` ONLY when Qdrant client is
        available, the target collection exists, and ``qdrant.delete(..., wait=True)`` confirms
        ``UpdateStatus.COMPLETED``. Otherwise rows remain ``pending`` for idempotent retry.
        """
        if not article_ids:
            return True, None

        async with session_factory() as guard:
            if await guard.scalar(select(Article.id).where(Article.id.in_(article_ids)).limit(1)):
                return False, "Outbox references a live article"
        confirmed = False
        err_msg: str | None = None
        if qdrant is None:
            err_msg = "Qdrant client unavailable (QDRANT_URL is not configured)"
        else:
            try:
                exists_flag = await qdrant.collection_exists(
                    collection_name=self.settings.qdrant_collection
                )
                if not exists_flag:
                    err_msg = (
                        f"Qdrant collection '{self.settings.qdrant_collection}' does not exist"
                    )
                else:
                    res = await qdrant.delete(
                        collection_name=self.settings.qdrant_collection,
                        points_selector=Filter(
                            must=[
                                FieldCondition(
                                    key="article_id",
                                    match=MatchAny(any=[str(aid) for aid in article_ids]),
                                )
                            ]
                        ),
                        wait=True,
                    )
                    status_val = getattr(res, "status", None)
                    if status_val == UpdateStatus.COMPLETED:
                        confirmed = True
                    else:
                        err_msg = f"Qdrant delete did not confirm completion (status={status_val})"
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_CHARS]

        if not confirmed:
            logger.warning(
                "retention_qdrant_delete_failed",
                count=len(article_ids),
                error=err_msg,
            )

        async with session_factory() as session:
            async with session.begin():
                dialect = session.bind.dialect.name if session.bind is not None else "postgresql"
                outbox_stmt = (
                    select(RetentionOutbox)
                    .where(
                        RetentionOutbox.article_id.in_(article_ids),
                        RetentionOutbox.status != "completed",
                    )
                    .order_by(RetentionOutbox.id.asc())
                )
                if dialect == "postgresql":
                    outbox_stmt = outbox_stmt.with_for_update()

                rows = list((await session.scalars(outbox_stmt)).all())
                for row in rows:
                    row.attempt_count += 1
                    row.updated_at = now
                    if confirmed:
                        row.status = "completed"
                        row.completed_at = now
                        row.last_error = None
                    else:
                        row.status = "pending"
                        row.last_error = err_msg

        return confirmed, err_msg

    async def _drain_pending_outbox(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        qdrant: AsyncQdrantClient | None,
        batch_size: int,
        now: datetime,
        t0: float,
        max_runtime_sec: float,
    ) -> tuple[int, list[str]]:
        """Retry previously pending outbox rows safely and idempotently."""
        completed_total = 0
        errors: list[str] = []

        while (time.monotonic() - t0) < max_runtime_sec:
            async with session_factory() as session:
                pending_ids = list(
                    (
                        await session.scalars(
                            select(RetentionOutbox.article_id)
                            .where(RetentionOutbox.status == "pending")
                            .order_by(RetentionOutbox.updated_at.asc(), RetentionOutbox.id.asc())
                            .limit(batch_size)
                        )
                    ).all()
                )
            if not pending_ids:
                break

            ok, err = await self._delete_qdrant_for_article_ids(
                session_factory,
                qdrant=qdrant,
                article_ids=pending_ids,
                now=now,
            )
            if ok:
                completed_total += len(pending_ids)
            else:
                if err:
                    errors.append(f"outbox_retry: {err}")
                break

        return completed_total, errors

    async def _orphan_count(self, session: AsyncSession, client: AsyncQdrantClient) -> int:
        """Observe only. Never issue an age-based or implicit orphan deletion."""
        offset = None
        orphans = 0
        while True:
            points, offset = await client.scroll(
                collection_name=self.settings.qdrant_collection,
                limit=256,
                offset=offset,
                with_payload=["article_id"],
                with_vectors=False,
            )
            ids = []
            for point in points:
                try:
                    ids.append(UUID(str((point.payload or {}).get("article_id"))))
                except ValueError:
                    orphans += 1
            if ids:
                known = set(await session.scalars(select(Article.id).where(Article.id.in_(ids))))
                orphans += sum(aid not in known for aid in ids)
            if offset is None:
                return orphans

    async def audit(
        self,
        session: AsyncSession,
        *,
        now_utc: datetime | None = None,
    ) -> RetentionAuditReport:
        """Audit PostgreSQL, retention_outbox, and Qdrant invariants without mutating state."""
        now = ensure_utc(now_utc) if now_utc is not None else get_utc_now()
        days = self.settings.news_retention_days
        cutoff = compute_retention_cutoff(now, retention_days=days)

        expired_ids = list(
            await session.scalars(select(Article.id).where(eligible(now, self.settings)))
        )
        expired_pg = len(expired_ids)
        empty_clusters = int(
            (
                await session.scalar(
                    select(func.count(EventCluster.id)).where(
                        ~exists(select(1).where(Article.cluster_id == EventCluster.id))
                    )
                )
            )
            or 0
        )

        # Verify stored EventCluster vi/en counts match actual Article rows
        actual_counts_rows = (
            await session.execute(
                select(
                    Article.cluster_id,
                    Article.lang,
                    func.count(Article.id),
                )
                .where(Article.cluster_id.is_not(None))
                .group_by(Article.cluster_id, Article.lang)
            )
        ).all()
        actual_map: dict[UUID, dict[str, int]] = {}
        for cid, lang_val, cnt in actual_counts_rows:
            if cid is not None:
                actual_map.setdefault(cid, {"vi": 0, "en": 0})[str(lang_val)] = int(cnt)

        clusters = list((await session.scalars(select(EventCluster))).all())
        count_mismatches = 0
        for cl in clusters:
            counts = actual_map.get(cl.id, {"vi": 0, "en": 0})
            if cl.vi_article_count != counts["vi"] or cl.en_article_count != counts["en"]:
                count_mismatches += 1

        orphan_entities = int(
            (
                await session.scalar(
                    select(func.count(Entity.id)).where(
                        ~exists(select(1).where(ArticleEntity.entity_id == Entity.id))
                    )
                )
            )
            or 0
        )

        pending_outbox = int(
            (
                await session.scalar(
                    select(func.count(RetentionOutbox.id)).where(
                        RetentionOutbox.status == "pending"
                    )
                )
            )
            or 0
        )

        qdrant, own_qdrant = self._open_qdrant()
        try:
            expired_qdrant, qdrant_err = await self._count_expired_qdrant_points(
                qdrant, expired_ids
            )
            orphan_points = 0
            if qdrant is not None and not qdrant_err:
                try:
                    orphan_points = await self._orphan_count(session, qdrant)
                except Exception as exc:
                    qdrant_err = f"Qdrant audit unavailable: {type(exc).__name__}"
        finally:
            if own_qdrant and qdrant is not None:
                await qdrant.close()

        issues: list[str] = []
        if orphan_points:
            issues.append(f"{orphan_points} orphan Qdrant point(s)")
        if expired_pg > 0:
            issues.append(f"{expired_pg} expired article(s) in PostgreSQL")
        if empty_clusters > 0:
            issues.append(f"{empty_clusters} empty event cluster(s) in PostgreSQL")
        if count_mismatches > 0:
            issues.append(f"{count_mismatches} cluster count mismatch(es) in PostgreSQL")
        if orphan_entities > 0:
            issues.append(f"{orphan_entities} orphaned entity row(s) in PostgreSQL")
        if pending_outbox > 0:
            issues.append(f"{pending_outbox} pending retention_outbox row(s)")
        if qdrant_err is not None:
            issues.append(qdrant_err)
        if expired_qdrant > 0:
            issues.append(f"{expired_qdrant} expired point(s) in Qdrant")

        return RetentionAuditReport(
            now_utc=_iso_utc(now),
            cutoff_utc=_iso_utc(cutoff),
            retention_days=days,
            healthy=len(issues) == 0,
            expired_articles_in_pg=expired_pg,
            orphan_qdrant_points=orphan_points,
            empty_clusters_in_pg=empty_clusters,
            cluster_count_mismatches=count_mismatches,
            orphan_entities_in_pg=orphan_entities,
            pending_outbox_rows=pending_outbox,
            expired_qdrant_points=expired_qdrant,
            issues=issues,
        )
