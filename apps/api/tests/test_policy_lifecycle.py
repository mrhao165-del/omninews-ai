"""Boundary and rollback evidence for versioned archive retention."""

from datetime import UTC, datetime, timedelta
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct
from sqlalchemy import func, select

from src.core.config import Settings
from src.db.models import Article, RetentionLog, Source
from src.db.models import ArticleRetentionDecision as Row
from src.nlp.enrichment import encode_embedding_bytes
from src.retention.archive import Factory, score_articles
from src.retention.audit import archive_report, mark_backfill_ready, sync_decisions
from src.retention.service import NewsRetentionService
from src.vector.qdrant_setup import ensure_qdrant_collection
from tests.test_weekly_retention_acceptance import _make_mem_db, _unit_vec

NOW = datetime(2026, 12, 28, tzinfo=UTC)


def config() -> Settings:
    return Settings(
        _env_file=None,
        app_env="test",
        news_retention_delete_enabled=True,
        news_importance_scoring_enabled=True,
        news_intelligent_retention_enabled=True,
    )


async def seed(sf: Factory, ages: list[int]) -> list[UUID]:
    ids = [uuid4() for i in ages]
    async with sf.begin() as s:
        s.add(
            Source(
                id=1,
                slug="a",
                name="a",
                lang="vi",
                feed_url="https://example.org/feed",
                default_topic="tech_ai",
            )
        )
        await s.flush()
        for uid, age in zip(ids, ages, strict=True):
            s.add(
                Article(
                    id=uid,
                    source_id=1,
                    canonical_url=f"https://example.org/{uid}",
                    content_hash=uid.hex * 2,
                    lang="vi",
                    title="Một tin",
                    clean_content="tin tức " * 180,
                    published_at=NOW - timedelta(days=age),
                    topic="tech_ai",
                    chunk_count=1,
                    event_embedding=encode_embedding_bytes(_unit_vec(3)),
                )
            )
    return ids


@pytest.mark.asyncio
async def test_r_t01_to_t08_t17_t21_protected_survivors() -> None:
    engine, sf = await _make_mem_db()
    client = AsyncQdrantClient(location=":memory:")
    cfg = config()
    try:
        ids = await seed(sf, [3, 7, 8, 10, 15, 25, 31, 50, 50, 50])
        svc = NewsRetentionService(cfg, client)
        assert (await svc.apply(sf, now_utc=NOW)).noop_reason
        await ensure_qdrant_collection(client, cfg.qdrant_collection)
        await client.upsert(
            cfg.qdrant_collection,
            points=[
                PointStruct(
                    id=str(uid),
                    vector={"dense": _unit_vec(3)},
                    payload={"article_id": str(uid), "published_at_ts": 1},
                )
                for uid in ids
            ],
        )
        async with sf.begin() as session:
            session.add(RetentionLog(kind="ready", checkpoint="backfill:v1", policy_version="v1"))
            for i, (age, days) in enumerate(
                [
                    (3, 7),
                    (7, 7),
                    (8, 7),
                    (10, 14),
                    (15, 14),
                    (25, 30),
                    (31, 30),
                    (50, 7),
                    (50, 7),
                    (50, 7),
                ]
            ):
                if i == 7:
                    continue
                session.add(
                    Row(
                        article_id=ids[i],
                        importance_score={7: 20, 14: 65, 30: 90}[days],
                        retention_tier={7: "standard", 14: "important", 30: "high_value"}[days],
                        score_breakdown={},
                        decision_reasons=[],
                        retain_until=NOW + timedelta(days=days - age),
                        evaluated_at=NOW,
                        policy_version="v0" if i == 8 else "v1",
                        is_cluster_representative=days > 7,
                        sync_status="pending" if i == 9 else "completed",
                        finalized=True,
                    )
                )
        async with sf() as s:
            dry = await svc.dry_run(s, now_utc=NOW)
            assert dry.expired_articles == dry.expired_qdrant_points == 3
        before = await archive_report(sf, cfg, now=NOW)
        assert before["counts"]["deletion_candidate"] == 3
        result = await svc.apply(sf, now_utc=NOW)
        assert result.articles_deleted == 3 and not result.errors
        points = await client.retrieve(cfg.qdrant_collection, [str(uid) for uid in ids])
        assert {point.id for point in points} == {
            str(uid) for i, uid in enumerate(ids) if i not in {2, 4, 6}
        }
        async with sf() as s:
            assert set(await s.scalars(select(Article.id))) == {
                uid for i, uid in enumerate(ids) if i not in {2, 4, 6}
            }
    finally:
        await client.close()
        await engine.dispose()


@pytest.mark.asyncio
async def test_r_t12_t13_t23_t24_backfill_retry_and_trial() -> None:
    engine, sf = await _make_mem_db()
    client = AsyncQdrantClient(location=":memory:")
    cfg = config()
    try:
        ids = await seed(sf, [8] * 24)
        with (
            patch("src.retention.archive.score_cluster", side_effect=TimeoutError),
            pytest.raises(TimeoutError),
        ):
            await score_articles(sf, cfg, backfill=True, now=NOW)
        preview = await score_articles(sf, cfg, backfill=True, preview=True, now=NOW)
        assert preview["evaluated"] == 24
        async with sf() as s:
            assert not await s.scalar(select(func.count(Row.article_id)))
            assert not await s.scalar(select(func.count(RetentionLog.id)))
        await score_articles(sf, cfg, backfill=True, now=NOW)
        assert (await score_articles(sf, cfg, backfill=True, now=NOW))["evaluated"] == 0
        await ensure_qdrant_collection(client, cfg.qdrant_collection)
        assert (await sync_decisions(sf, cfg, client))["deferred"] == 24
        assert not await mark_backfill_ready(sf, cfg)
        await client.upsert(
            cfg.qdrant_collection,
            points=[
                PointStruct(
                    id=str(uid), vector={"dense": _unit_vec(3)}, payload={"article_id": str(uid)}
                )
                for uid in ids
            ],
        )
        assert (await sync_decisions(sf, cfg, client))["synced"] == 24
        assert await mark_backfill_ready(sf, cfg)
        svc = NewsRetentionService(cfg, client)
        assert (await svc.apply(sf, now_utc=NOW)).articles_deleted == 20
        assert (await svc.apply(sf, now_utc=NOW)).articles_deleted == 0
        assert (await client.count(cfg.qdrant_collection)).count == 4
    finally:
        await client.close()
        await engine.dispose()


@pytest.mark.asyncio
async def test_retry_fairness_and_read_only_orphan_audit() -> None:
    engine, sf = await _make_mem_db()
    client = AsyncQdrantClient(location=":memory:")
    cfg = config()
    name = cfg.qdrant_collection
    try:
        ids = sorted(await seed(sf, [8, 8]))
        await ensure_qdrant_collection(client, name)
        orphan = uuid4()
        await client.upsert(
            name,
            points=[
                PointStruct(
                    id=str(uid), vector={"dense": _unit_vec(3)}, payload={"article_id": str(uid)}
                )
                for uid in (orphan, ids[-1])
            ],
        )
        await score_articles(sf, cfg, backfill=True, now=NOW)
        assert (await sync_decisions(sf, cfg, client, limit=1))["deferred"] == 1
        assert (await sync_decisions(sf, cfg, client, limit=1))["synced"] == 1
        assert not await mark_backfill_ready(sf, cfg)
        async with sf() as s:
            report = await NewsRetentionService(cfg, client).audit(s, now_utc=NOW)
        assert report.orphan_qdrant_points == 1 and not report.healthy
        assert (await client.count(name)).count == 2
    finally:
        await client.close()
        await engine.dispose()
