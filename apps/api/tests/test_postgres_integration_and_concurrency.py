"""Real PostgreSQL 16 + Real Qdrant Server integration & concurrency verification suite.

Covers:
- Alembic on PG16 (0001 -> 0005 -> 0004 -> 0005 -> 0003 -> 0005) + catalog checks
- PostgreSQL 16 EXPLAIN (ANALYZE, BUFFERS) index scan & latency benchmark on 10,000 articles
- A-T15: Dual concurrent NewsRetentionService workers + 0 leaked advisory locks (Supavisor)
- A-T16: Concurrent EventClusteringService + NewsRetentionService (zero lost articles/drift)
- A-T13 / A-T14: Real Qdrant 7 payload indexes, multi-chunk delete, fail-closed outbox retry
- PR #2 (when present on integrated branch): 5-way concurrent DB lease + 0 leaked locks

SAFETY GUARD: Refuses to execute against any cloud/production PostgreSQL or Qdrant endpoint.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import os
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import UUID, uuid4

import httpx
import numpy as np
import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct, SparseVector
from sqlalchemy import insert as sa_insert
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.core.config import Settings
from src.core.retention import compute_retention_cutoff, override_utc_now
from src.db.models import (
    Article,
    ArticleEntity,
    Entity,
    EventCluster,
    RetentionOutbox,
    Source,
)
from src.db.session import get_db_session
from src.main import app
from src.nlp.clustering import EventClusteringService, _l2_normalize
from src.nlp.enrichment import encode_embedding_bytes, make_chunk_point_id
from src.retention.service import NewsRetentionService
from src.vector.qdrant_setup import ensure_qdrant_collection, inspect_qdrant_collection
from tests.retention_fixtures import seed_standard_backfill

pytestmark = [pytest.mark.pg_integration, pytest.mark.asyncio]

_API_DIR = Path(__file__).resolve().parents[1]
_FIXED_NOW = datetime(2026, 12, 28, 12, 0, 0, tzinfo=UTC)
_ALLOWED_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "postgres", "qdrant"})
_FORBIDDEN_HOST_TOKENS = (
    "supabase.com",
    "supabase.co",
    "rds.amazonaws.com",
    "neon.tech",
    "render.com",
    "railway.app",
    "fly.dev",
    "cloud.qdrant.io",
)


def _assert_local_safe_url(raw_url: str, *, label: str) -> str:
    cleaned = raw_url.strip()
    lower = cleaned.lower()
    if any(tok in lower for tok in _FORBIDDEN_HOST_TOKENS):
        raise RuntimeError(f"SAFETY BLOCK: Refusing to run {label} against cloud URL.")
    parsed = urlparse(cleaned.replace("postgresql+asyncpg://", "postgresql://"))
    host = (parsed.hostname or "").lower()
    if host not in _ALLOWED_LOCAL_HOSTS:
        raise RuntimeError(
            f"SAFETY BLOCK: {label} host '{host}' is not in local allowlist {_ALLOWED_LOCAL_HOSTS}."
        )
    if os.environ.get("APP_ENV", "").strip().lower() == "production":
        raise RuntimeError("SAFETY BLOCK: Refusing to run pg_integration with APP_ENV=production.")
    return cleaned


def _get_test_urls() -> tuple[str, str]:
    pg_url = _assert_local_safe_url(
        os.environ.get(
            "TEST_POSTGRES_URL",
            "postgresql+asyncpg://omninews:omninews_dev@127.0.0.1:5432/omninews_test",
        ),
        label="TEST_POSTGRES_URL",
    )
    qdrant_url = _assert_local_safe_url(
        os.environ.get("TEST_QDRANT_URL", "http://127.0.0.1:6333"),
        label="TEST_QDRANT_URL",
    )
    return pg_url, qdrant_url


def _unit_vec(seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(1024).astype(np.float32)
    return [float(x) for x in _l2_normalize(v).tolist()]


async def _run_alembic_async(pg_url: str, *args: str) -> None:
    env = {**os.environ, "DATABASE_URL": pg_url, "APP_ENV": "test"}
    await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-m", "alembic", *args],
        cwd=_API_DIR,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )


async def _reset_pg_schema_and_migrate(pg_url: str) -> None:
    engine = create_async_engine(pg_url)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("DROP SCHEMA IF EXISTS public CASCADE"))
            await conn.execute(text("CREATE SCHEMA public"))
    finally:
        await engine.dispose()

    await _run_alembic_async(pg_url, "upgrade", "head")


async def _count_session_advisory_locks(pg_url: str) -> int:
    engine = create_async_engine(pg_url)
    try:
        async with engine.connect() as conn:
            val = await conn.scalar(
                text("SELECT count(*) FROM pg_locks WHERE locktype = 'advisory'")
            )
            return int(val or 0)
    finally:
        await engine.dispose()


async def test_pg16_alembic_full_upgrade_0001_to_0005_downgrade_and_schema_invariants() -> None:
    """Real PG16 Alembic 0001 -> 0005 -> 0004 -> 0005 -> 0003 -> 0005 + FK/index checks."""
    pg_url, _ = _get_test_urls()
    await _reset_pg_schema_and_migrate(pg_url)

    engine = create_async_engine(pg_url)
    try:
        async with engine.connect() as conn:
            tables = set(
                (
                    await conn.scalars(
                        text(
                            "SELECT table_name FROM information_schema.tables "
                            "WHERE table_schema = 'public'"
                        )
                    )
                ).all()
            )
            assert {
                "sources",
                "event_clusters",
                "articles",
                "entities",
                "article_entities",
                "ingestion_runs",
                "retention_outbox",
                "article_retention_decisions",
                "retention_logs",
            }.issubset(tables)

            indexes = set(
                (
                    await conn.scalars(
                        text("SELECT indexname FROM pg_indexes WHERE schemaname = 'public'")
                    )
                ).all()
            )
            assert "idx_articles_published_id_desc" in indexes
            assert "idx_retention_outbox_status_updated" in indexes

            assert "ix_article_retention_decisions_retain_until" in indexes

            # retention_outbox MUST have ZERO foreign keys (survives article deletion!)
            outbox_fks = list(
                (
                    await conn.scalars(
                        text(
                            "SELECT constraint_name FROM information_schema.table_constraints "
                            "WHERE table_schema = 'public' "
                            "AND table_name = 'retention_outbox' "
                            "AND constraint_type = 'FOREIGN KEY'"
                        )
                    )
                ).all()
            )
            assert outbox_fks == []

            # Verify CASCADE on article_entities & SET NULL on articles.cluster_id
            fk_rules = {
                (str(r[0]), str(r[1])): str(r[2])
                for r in (
                    await conn.execute(
                        text(
                            "SELECT tc.table_name, kcu.column_name, rc.delete_rule "
                            "FROM information_schema.table_constraints tc "
                            "JOIN information_schema.key_column_usage kcu "
                            "  ON tc.constraint_name = kcu.constraint_name "
                            "JOIN information_schema.referential_constraints rc "
                            "  ON tc.constraint_name = rc.constraint_name "
                            "WHERE tc.table_schema = 'public' "
                            "AND tc.constraint_type = 'FOREIGN KEY'"
                        )
                    )
                ).all()
            }
            assert fk_rules.get(("article_entities", "article_id")) == "CASCADE"
            assert fk_rules.get(("article_retention_decisions", "article_id")) == "CASCADE"
            assert fk_rules.get(("articles", "cluster_id")) == "SET NULL"
    finally:
        await engine.dispose()

    for direction, revision in (
        ("downgrade", "0004_retention_outbox"),
        ("upgrade", "0005_intelligent_retention"),
    ):
        await _run_alembic_async(pg_url, direction, revision)
        engine = create_async_engine(pg_url)
        try:
            async with engine.connect() as conn:
                assert (
                    await conn.scalar(text("SELECT version_num FROM alembic_version")) == revision
                )
                names = set(
                    await conn.scalars(
                        text(
                            "SELECT table_name FROM information_schema.tables "
                            "WHERE table_schema = 'public'"
                        )
                    )
                )
                assert "retention_outbox" in names
                for table in ("article_retention_decisions", "retention_logs"):
                    assert (table in names) == (direction == "upgrade")
        finally:
            await engine.dispose()

    # Downgrade to 0003 and verify clean removal, then re-upgrade to head
    await _run_alembic_async(pg_url, "downgrade", "0003_article_event_emb")
    engine = create_async_engine(pg_url)
    try:
        async with engine.connect() as conn:
            tables_after_down = set(
                (
                    await conn.scalars(
                        text(
                            "SELECT table_name FROM information_schema.tables "
                            "WHERE table_schema = 'public'"
                        )
                    )
                ).all()
            )
            indexes_after_down = set(
                (
                    await conn.scalars(
                        text("SELECT indexname FROM pg_indexes WHERE schemaname = 'public'")
                    )
                ).all()
            )
            assert "retention_outbox" not in tables_after_down
            assert "idx_articles_published_id_desc" not in indexes_after_down
    finally:
        await engine.dispose()

    await _run_alembic_async(pg_url, "upgrade", "head")


async def test_pg16_10k_articles_explain_analyze_and_api_latency() -> None:
    """Real PG16 EXPLAIN (ANALYZE, BUFFERS) on 10,000 articles confirms index scan & low latency."""
    pg_url, _ = _get_test_urls()
    await _reset_pg_schema_and_migrate(pg_url)

    engine = create_async_engine(pg_url, pool_size=5)
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with sf() as s:
            yield s

    app.dependency_overrides[get_db_session] = _override_db
    try:
        async with sf() as session:
            src_vi = Source(
                slug="vne-pg10k",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.pg10k/rss",
                default_topic="tech_ai",
            )
            src_en = Source(
                slug="cnbc-pg10k",
                name="CNBC",
                lang="en",
                feed_url="https://cnbc.pg10k/rss",
                default_topic="finance_macro",
            )
            session.add_all([src_vi, src_en])
            await session.flush()

            # 10,000 articles spanning ~10.4 days (both valid <7d and expired >7d)
            rows = [
                {
                    "id": uuid4(),
                    "source_id": src_vi.id if i % 2 == 0 else src_en.id,
                    "cluster_id": None,
                    "canonical_url": f"https://pg10k.example/a/{i}",
                    "content_hash": f"{i + 1:064x}",
                    "lang": "vi" if i % 2 == 0 else "en",
                    "title": f"PostgreSQL 10k scale headline {i}",
                    "lead_excerpt": f"Short excerpt {i}",
                    "clean_content": f"Clean body text for article {i}.",
                    "published_at": _FIXED_NOW - timedelta(minutes=i * 1.5),
                    "ingested_at": _FIXED_NOW,
                    "topic": "tech_ai" if i % 2 == 0 else "finance_macro",
                    "sentiment_label": "positive" if i % 3 == 0 else "neutral",
                    "sentiment_score": 0.8,
                    "chunk_count": 0,
                }
                for i in range(10_000)
            ]
            for start in range(0, len(rows), 2000):
                await session.execute(sa_insert(Article), rows[start : start + 2000])
            await session.commit()

            await session.execute(text("ANALYZE articles"))
            await session.execute(text("ANALYZE sources"))

            cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)
            plan_json = (
                await session.execute(
                    text(
                        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) "
                        "SELECT articles.id, articles.published_at "
                        "FROM articles "
                        "WHERE articles.published_at >= :cutoff "
                        "ORDER BY articles.published_at DESC, articles.id DESC "
                        "LIMIT 20 OFFSET 0"
                    ),
                    {"cutoff": cutoff},
                )
            ).scalar_one()

            plan_root = plan_json[0]
            plan_str = str(plan_root)
            exec_ms = float(plan_root.get("Execution Time", 9999.0))
            assert "Index" in plan_str and "idx_articles_published" in plan_str, (
                f"Expected index scan on idx_articles_published*, got: {plan_str[:500]}"
            )
            assert exec_ms < 50.0, f"PG16 EXPLAIN execution time too high: {exec_ms}ms"

        with override_utc_now(_FIXED_NOW):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                latencies_ms: list[float] = []
                for p in (1, 2, 5, 10, 25):
                    t0 = time.monotonic()
                    r = await client.get("/api/v1/articles", params={"page": p, "page_size": 20})
                    latencies_ms.append((time.monotonic() - t0) * 1000.0)
                    assert r.status_code == 200
                    assert len(r.json()["items"]) == 20
                print(
                    f"\n[PG16 10k Benchmark] EXPLAIN={exec_ms:.2f}ms | "
                    f"API pages(1,2,5,10,25) max={max(latencies_ms):.2f}ms"
                )
                assert max(latencies_ms) < 500.0
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


async def test_pg16_a_t15_dual_concurrent_cleanup_workers_and_zero_advisory_lock_leak() -> None:
    """A-T15 on real PG16 + Qdrant: 2 concurrent workers, 150 expired + 25 valid, 0 leaked locks."""
    pg_url, qdrant_url = _get_test_urls()
    await _reset_pg_schema_and_migrate(pg_url)

    collection = f"omninews_pg_at15_{uuid4().hex[:8]}"
    engine = create_async_engine(pg_url, pool_size=10)
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    qdrant = AsyncQdrantClient(url=qdrant_url, timeout=15, check_compatibility=False)

    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)
    old_t = cutoff - timedelta(hours=6)
    new_t = _FIXED_NOW - timedelta(hours=2)
    vec = _unit_vec(15)

    try:
        await ensure_qdrant_collection(qdrant, collection)
        exp_ids: list[UUID] = []
        valid_ids: list[UUID] = []

        async with sf() as session:
            src = Source(
                slug="vne-pg15",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.pg15/rss",
                default_topic="tech_ai",
            )
            session.add(src)
            await session.flush()

            e_old = Entity(
                canonical_name="Old Entity PG15",
                normalized_key="old_entity_pg15",
                entity_type="organization",
            )
            e_shared = Entity(
                canonical_name="Shared Entity PG15",
                normalized_key="shared_entity_pg15",
                entity_type="organization",
            )
            session.add_all([e_old, e_shared])
            await session.flush()

            cl_exp = EventCluster(
                id=uuid4(),
                canonical_title_vi="Cụm cũ PG15",
                primary_topic="tech_ai",
                first_seen_at=old_t,
                last_updated_at=old_t,
                vi_article_count=150,
                en_article_count=0,
                sentiment_neu_count=150,
                centroid_embedding=encode_embedding_bytes(vec),
            )
            cl_valid = EventCluster(
                id=uuid4(),
                canonical_title_vi="Cụm mới PG15",
                primary_topic="tech_ai",
                first_seen_at=new_t,
                last_updated_at=new_t,
                vi_article_count=25,
                en_article_count=0,
                sentiment_pos_count=25,
                centroid_embedding=encode_embedding_bytes(vec),
            )
            session.add_all([cl_exp, cl_valid])
            await session.flush()

            for i in range(150):
                aid = uuid4()
                exp_ids.append(aid)
                session.add(
                    Article(
                        id=aid,
                        source_id=src.id,
                        cluster_id=cl_exp.id,
                        canonical_url=f"https://vne.pg15/exp-{i}",
                        content_hash=f"{i + 1:064x}",
                        lang="vi",
                        title=f"Expired PG15 #{i}",
                        clean_content="Old body",
                        published_at=old_t - timedelta(minutes=i),
                        topic="tech_ai",
                        sentiment_label="neutral",
                        sentiment_score=0.5,
                        chunk_count=2,
                        event_embedding=encode_embedding_bytes(vec),
                    )
                )
            for i in range(25):
                aid = uuid4()
                valid_ids.append(aid)
                session.add(
                    Article(
                        id=aid,
                        source_id=src.id,
                        cluster_id=cl_valid.id,
                        canonical_url=f"https://vne.pg15/valid-{i}",
                        content_hash=f"{i + 1000:064x}",
                        lang="vi",
                        title=f"Valid PG15 #{i}",
                        clean_content="Fresh body",
                        published_at=new_t - timedelta(minutes=i),
                        topic="tech_ai",
                        sentiment_label="positive",
                        sentiment_score=0.9,
                        chunk_count=2,
                        event_embedding=encode_embedding_bytes(vec),
                    )
                )
            await session.flush()
            session.add_all(
                [
                    ArticleEntity(
                        article_id=exp_ids[0],
                        entity_id=e_old.id,
                        mention_text="Old Entity PG15",
                        confidence=0.9,
                    ),
                    ArticleEntity(
                        article_id=exp_ids[1],
                        entity_id=e_shared.id,
                        mention_text="Shared Entity PG15",
                        confidence=0.9,
                    ),
                    ArticleEntity(
                        article_id=valid_ids[0],
                        entity_id=e_shared.id,
                        mention_text="Shared Entity PG15",
                        confidence=0.95,
                    ),
                ]
            )
            await seed_standard_backfill(session, _FIXED_NOW)
            await session.commit()

        # Seed 2 chunks per article in real Qdrant server (300 expired + 50 valid = 350 points)
        pts: list[PointStruct] = []
        for aid in exp_ids:
            for c_idx in range(2):
                pts.append(
                    PointStruct(
                        id=make_chunk_point_id(aid, c_idx),
                        vector={"dense": vec, "sparse": SparseVector(indices=[1], values=[1.0])},
                        payload={"article_id": str(aid), "published_at_ts": int(old_t.timestamp())},
                    )
                )
        for aid in valid_ids:
            for c_idx in range(2):
                pts.append(
                    PointStruct(
                        id=make_chunk_point_id(aid, c_idx),
                        vector={"dense": vec, "sparse": SparseVector(indices=[1], values=[1.0])},
                        payload={"article_id": str(aid), "published_at_ts": int(new_t.timestamp())},
                    )
                )
        for start in range(0, len(pts), 100):
            await qdrant.upsert(
                collection_name=collection,
                points=pts[start : start + 100],
                wait=True,
            )

        cfg = Settings(
            _env_file=None,
            app_env="test",
            database_url=pg_url,
            qdrant_url=qdrant_url,
            qdrant_collection=collection,
            news_retention_days=7,
            news_retention_batch_size=100,
            news_retention_delete_enabled=True,
            news_intelligent_retention_enabled=True,
            news_importance_scoring_enabled=True,
            news_retention_trial_mode=False,
        )
        svc1 = NewsRetentionService(settings=cfg, qdrant_client=qdrant)
        svc2 = NewsRetentionService(settings=cfg, qdrant_client=qdrant)

        r1, r2 = await asyncio.gather(
            svc1.apply(sf, now_utc=_FIXED_NOW),
            svc2.apply(sf, now_utc=_FIXED_NOW),
        )
        assert r1.errors == []
        assert r2.errors == []
        assert r1.articles_deleted + r2.articles_deleted == 150

        async with sf() as s_chk:
            rem_ids = set((await s_chk.scalars(select(Article.id))).all())
            assert rem_ids == set(valid_ids)
            ent_keys = list((await s_chk.scalars(select(Entity.normalized_key))).all())
            assert ent_keys == ["shared_entity_pg15"]
            aud = await svc1.audit(s_chk, now_utc=_FIXED_NOW)
            assert aud.healthy is True
            assert aud.expired_articles_in_pg == 0
            assert aud.pending_outbox_rows == 0
            assert aud.expired_qdrant_points == 0

        q_count = int((await qdrant.count(collection_name=collection, exact=True)).count or 0)
        assert q_count == 50  # 25 valid articles * 2 chunks

        # Supavisor :6543 safety proof: ZERO session-scoped advisory locks left behind!
        assert await _count_session_advisory_locks(pg_url) == 0
    finally:
        with contextlib.suppress(Exception):
            await qdrant.delete_collection(collection_name=collection)
        await qdrant.close()
        await engine.dispose()


async def test_pg16_a_t16_concurrent_ingestion_clustering_and_retention_cleanup() -> None:
    """A-T16 on real PG16 + Qdrant: Concurrent clustering + retention (0 lost articles/drift)."""
    pg_url, qdrant_url = _get_test_urls()
    await _reset_pg_schema_and_migrate(pg_url)

    collection = f"omninews_pg_at16_{uuid4().hex[:8]}"
    engine = create_async_engine(pg_url, pool_size=10)
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    qdrant = AsyncQdrantClient(url=qdrant_url, timeout=15, check_compatibility=False)

    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)
    old_t = cutoff - timedelta(hours=8)
    new_t = _FIXED_NOW - timedelta(hours=2)
    vec_a = _unit_vec(161)
    vec_b = _unit_vec(162)

    try:
        await ensure_qdrant_collection(qdrant, collection)
        cid_empty_soon = uuid4()
        cid_partial = uuid4()
        valid_expected_ids: set[UUID] = set()
        new_wave_ids: list[list[UUID]] = [[], [], []]

        async with sf() as session:
            src_vi = Source(
                slug="vne-pg16",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.pg16/rss",
                default_topic="tech_ai",
            )
            src_en = Source(
                slug="cnbc-pg16",
                name="CNBC",
                lang="en",
                feed_url="https://cnbc.pg16/rss",
                default_topic="tech_ai",
            )
            session.add_all([src_vi, src_en])
            await session.flush()

            session.add_all(
                [
                    EventCluster(
                        id=cid_empty_soon,
                        canonical_title_vi="Cụm chỉ có bài cũ sắp bị xóa",
                        primary_topic="tech_ai",
                        first_seen_at=old_t,
                        last_updated_at=old_t,
                        vi_article_count=15,
                        en_article_count=0,
                        sentiment_neg_count=15,
                        centroid_embedding=encode_embedding_bytes(vec_a),
                    ),
                    EventCluster(
                        id=cid_partial,
                        canonical_title_vi="Cụm hỗn hợp cũ và mới",
                        primary_topic="tech_ai",
                        first_seen_at=old_t,
                        last_updated_at=new_t,
                        vi_article_count=5,
                        en_article_count=15,
                        sentiment_pos_count=5,
                        sentiment_neg_count=15,
                        centroid_embedding=encode_embedding_bytes(vec_b),
                    ),
                ]
            )
            await session.flush()

            # 15 expired in cid_empty_soon + 15 expired in cid_partial + 60 unclustered expired = 90
            for i in range(15):
                session.add(
                    Article(
                        id=uuid4(),
                        source_id=src_vi.id,
                        cluster_id=cid_empty_soon,
                        canonical_url=f"https://vne.pg16/exp-a-{i}",
                        content_hash=f"{i + 1:064x}",
                        lang="vi",
                        title=f"Old A #{i}",
                        clean_content="Old A body",
                        published_at=old_t,
                        topic="tech_ai",
                        sentiment_label="negative",
                        sentiment_score=0.8,
                        chunk_count=1,
                        event_embedding=encode_embedding_bytes(vec_a),
                    )
                )
            for i in range(15):
                session.add(
                    Article(
                        id=uuid4(),
                        source_id=src_en.id,
                        cluster_id=cid_partial,
                        canonical_url=f"https://cnbc.pg16/exp-b-{i}",
                        content_hash=f"{i + 100:064x}",
                        lang="en",
                        title=f"Old B #{i}",
                        clean_content="Old B body",
                        published_at=old_t,
                        topic="tech_ai",
                        sentiment_label="negative",
                        sentiment_score=0.8,
                        chunk_count=1,
                        event_embedding=encode_embedding_bytes(vec_b),
                    )
                )
            for i in range(60):
                session.add(
                    Article(
                        id=uuid4(),
                        source_id=src_en.id,
                        cluster_id=None,
                        canonical_url=f"https://cnbc.pg16/exp-u-{i}",
                        content_hash=f"{i + 200:064x}",
                        lang="en",
                        title=f"Old Unclustered #{i}",
                        clean_content="Old U body",
                        published_at=old_t,
                        topic="tech_ai",
                        sentiment_label="neutral",
                        sentiment_score=0.5,
                        chunk_count=1,
                        event_embedding=encode_embedding_bytes(vec_a),
                    )
                )

            # 5 pre-existing valid articles in cid_partial
            for i in range(5):
                aid = uuid4()
                valid_expected_ids.add(aid)
                session.add(
                    Article(
                        id=aid,
                        source_id=src_vi.id,
                        cluster_id=cid_partial,
                        canonical_url=f"https://vne.pg16/keep-b-{i}",
                        content_hash=f"{i + 400:064x}",
                        lang="vi",
                        title=f"Bài mới sẵn có trong cụm B #{i}",
                        lead_excerpt="Tóm tắt bài mới sẵn có.",
                        clean_content="Fresh B body",
                        published_at=new_t,
                        topic="tech_ai",
                        sentiment_label="positive",
                        sentiment_score=0.9,
                        chunk_count=1,
                        event_embedding=encode_embedding_bytes(vec_b),
                    )
                )

            # 3 waves x 4 new unclustered valid articles targeting BOTH vec_a & vec_b concurrently!
            for w in range(3):
                for j in range(4):
                    aid = uuid4()
                    valid_expected_ids.add(aid)
                    new_wave_ids[w].append(aid)
                    use_b = j % 2 == 0
                    session.add(
                        Article(
                            id=aid,
                            source_id=src_vi.id if use_b else src_en.id,
                            cluster_id=None,
                            canonical_url=f"https://news.pg16/new-w{w}-{j}",
                            content_hash=f"{w * 100 + j + 600:064x}",
                            lang="vi" if use_b else "en",
                            title=f"Bài mới đang ingest wave {w} #{j}",
                            lead_excerpt="Tóm tắt bài mới ingest.",
                            clean_content="New ingested content",
                            published_at=new_t + timedelta(minutes=w * 5 + j),
                            topic="tech_ai",
                            sentiment_label="positive",
                            sentiment_score=0.92,
                            chunk_count=1,
                            event_embedding=encode_embedding_bytes(vec_b if use_b else vec_a),
                        )
                    )
            await seed_standard_backfill(session, _FIXED_NOW)
            await session.commit()

        cfg = Settings(
            _env_file=None,
            app_env="test",
            database_url=pg_url,
            qdrant_url=qdrant_url,
            qdrant_collection=collection,
            news_retention_days=7,
            news_retention_batch_size=25,  # Forces 4 PG transactions to maximize overlap!
            news_retention_delete_enabled=True,
            news_intelligent_retention_enabled=True,
            news_importance_scoring_enabled=True,
            news_retention_trial_mode=False,
        )
        ret_svc = NewsRetentionService(settings=cfg, qdrant_client=qdrant)
        cl_svc = EventClusteringService(settings=cfg, qdrant_client=qdrant)

        async def _cluster_waves() -> None:
            for wave in new_wave_ids:
                async with sf() as s_cl:
                    await cl_svc.cluster_articles(s_cl, wave, skip_qdrant=True)

        ret_rep, _ = await asyncio.gather(
            ret_svc.apply(sf, now_utc=_FIXED_NOW),
            _cluster_waves(),
        )
        assert ret_rep.errors == []
        assert ret_rep.articles_deleted == 90

        # Verify ZERO lost valid articles, ZERO cluster count drift, audit healthy, 0 leaked locks!
        async with sf() as s_chk:
            surviving_arts = list((await s_chk.scalars(select(Article))).all())
            assert {a.id for a in surviving_arts} == valid_expected_ids
            assert len(surviving_arts) == 17  # 5 pre-existing + 12 newly clustered
            assert all(a.cluster_id is not None for a in surviving_arts)

            aud = await ret_svc.audit(s_chk, now_utc=_FIXED_NOW)
            assert aud.healthy is True, f"Audit failed after concurrent A-T16: {aud.issues}"
            assert aud.cluster_count_mismatches == 0
            assert aud.empty_clusters_in_pg == 0
            assert aud.expired_articles_in_pg == 0

        assert await _count_session_advisory_locks(pg_url) == 0
    finally:
        with contextlib.suppress(Exception):
            await qdrant.delete_collection(collection_name=collection)
        await qdrant.close()
        await engine.dispose()


async def test_qdrant_server_a_t13_a_t14_real_indexes_multi_chunk_and_outbox_recovery() -> None:
    """Real Qdrant: 7 payload indexes, 3 chunks/article delete, fail-closed missing collection."""
    pg_url, qdrant_url = _get_test_urls()
    await _reset_pg_schema_and_migrate(pg_url)

    collection = f"omninews_pg_at13_{uuid4().hex[:8]}"
    engine = create_async_engine(pg_url, pool_size=5)
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    qdrant = AsyncQdrantClient(url=qdrant_url, timeout=15, check_compatibility=False)

    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)
    old_t = cutoff - timedelta(hours=3)
    new_t = _FIXED_NOW - timedelta(hours=3)
    art_exp = uuid4()
    art_keep = uuid4()
    vec = _unit_vec(13)

    try:
        async with sf() as session:
            src = Source(
                slug="vne-q13",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.q13/rss",
                default_topic="tech_ai",
            )
            session.add(src)
            await session.flush()
            session.add_all(
                [
                    Article(
                        id=art_exp,
                        source_id=src.id,
                        canonical_url="https://vne.q13/exp",
                        content_hash="a" * 64,
                        lang="vi",
                        title="Expired multi-chunk article",
                        clean_content="Old body",
                        published_at=old_t,
                        topic="tech_ai",
                        sentiment_label="neutral",
                        sentiment_score=0.5,
                        chunk_count=3,
                    ),
                    Article(
                        id=art_keep,
                        source_id=src.id,
                        canonical_url="https://vne.q13/keep",
                        content_hash="b" * 64,
                        lang="vi",
                        title="Valid multi-chunk article",
                        clean_content="Fresh body",
                        published_at=new_t,
                        topic="tech_ai",
                        sentiment_label="positive",
                        sentiment_score=0.9,
                        chunk_count=3,
                    ),
                ]
            )
            await seed_standard_backfill(session, _FIXED_NOW)
            await session.commit()

        cfg = Settings(
            _env_file=None,
            app_env="test",
            database_url=pg_url,
            qdrant_url=qdrant_url,
            qdrant_collection=collection,
            news_retention_days=7,
            news_retention_delete_enabled=True,
            news_intelligent_retention_enabled=True,
            news_importance_scoring_enabled=True,
            news_retention_trial_mode=False,
        )
        svc = NewsRetentionService(settings=cfg, qdrant_client=qdrant)

        # 1. Collection does NOT exist yet on real Qdrant -> outbox stays PENDING (P1 fail-closed!)
        rep_missing = await svc.apply(sf, now_utc=_FIXED_NOW)
        assert rep_missing.articles_deleted == 1
        assert rep_missing.outbox_completed == 0
        assert rep_missing.outbox_remaining_pending == 1
        assert any("does not exist" in e for e in rep_missing.errors)

        # 2. Provision real Qdrant collection, verify all 7 payload indexes, seed 3 chunks x 2 arts
        await ensure_qdrant_collection(qdrant, collection)
        info = await inspect_qdrant_collection(qdrant, collection)
        assert info["exists"] is True
        assert {
            "article_id",
            "cluster_id",
            "lang",
            "topic",
            "sentiment_label",
            "published_at_ts",
            "entities_normalized",
        }.issubset(set(info["payload_indexes"]))

        await qdrant.upsert(
            collection_name=collection,
            points=[
                PointStruct(
                    id=make_chunk_point_id(aid, c_idx),
                    vector={"dense": vec, "sparse": SparseVector(indices=[1], values=[1.0])},
                    payload={
                        "article_id": str(aid),
                        "chunk_index": c_idx,
                        "published_at_ts": int(ts.timestamp()),
                    },
                )
                for aid, ts in ((art_exp, old_t), (art_keep, new_t))
                for c_idx in range(3)
            ],
            wait=True,
        )

        # 3. Retry apply -> real Qdrant delete confirms COMPLETED, deletes 3 expired chunks only!
        rep_rec = await svc.apply(sf, now_utc=_FIXED_NOW)
        assert rep_rec.outbox_retried_completed == 1
        assert rep_rec.outbox_remaining_pending == 0
        assert rep_rec.qdrant_reconciled is True
        assert rep_rec.errors == []

        scrolled, _ = await qdrant.scroll(collection_name=collection, limit=20, with_payload=True)
        assert len(scrolled) == 3
        assert {str(p.payload["article_id"]) for p in scrolled if p.payload} == {str(art_keep)}

        async with sf() as s_chk:
            row = await s_chk.scalar(
                select(RetentionOutbox).where(RetentionOutbox.article_id == art_exp)
            )
            assert row is not None and row.status == "completed" and row.completed_at is not None
            aud = await svc.audit(s_chk, now_utc=_FIXED_NOW)
            assert aud.healthy is True
    finally:
        with contextlib.suppress(Exception):
            await qdrant.delete_collection(collection_name=collection)
        await qdrant.close()
        await engine.dispose()


async def test_pg16_pr2_ingestion_lease_concurrency_and_zero_advisory_lock_leak() -> None:
    """PR #2 on real PG16: 5 concurrent DB lease acquisitions -> exactly 1 wins, 0 leaked locks."""
    try:
        lease_mod: Any = importlib.import_module("src.ingestion.lease")
    except ModuleNotFoundError:
        pytest.skip("PR #2 src.ingestion.lease not present on this branch (verified on PR #6)")

    pg_url, _ = _get_test_urls()
    await _reset_pg_schema_and_migrate(pg_url)

    engine = create_async_engine(pg_url, pool_size=10)
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    from src.ingestion.schemas import IngestionBatchReport

    try:

        async def _try_one() -> UUID | None:
            async with sf() as session:
                res: UUID | None = await lease_mod.try_acquire_ingestion_lease(
                    session, lease_ttl_sec=600
                )
                return res

        results = await asyncio.gather(*(_try_one() for _ in range(5)))
        winners = [r for r in results if r is not None]
        assert len(winners) == 1, f"Expected exactly 1 lease winner, got {len(winners)}"
        assert results.count(None) == 4

        # Immediately after commit, transaction-scoped advisory lock MUST be 0 (Supavisor safe!)
        assert await _count_session_advisory_locks(pg_url) == 0

        # Finalize lease and verify a subsequent caller acquires cleanly
        async with sf() as session:
            await lease_mod.finalize_ingestion_lease(
                session,
                winners[0],
                report=IngestionBatchReport(run_id=str(winners[0]), status="completed"),
            )

        next_winner = await _try_one()
        assert next_winner is not None and next_winner != winners[0]
        assert await _count_session_advisory_locks(pg_url) == 0
    finally:
        await engine.dispose()


async def test_pg16_archive_sync_and_one_shot_trial() -> None:
    """An interrupted first rollout must not unlock the entire archive next hour."""
    from sqlalchemy import event

    from src.retention.archive import score_articles
    from src.retention.audit import mark_backfill_ready, sync_decisions
    from tests.test_policy_lifecycle import NOW, config, seed

    pg_url, qd_url = _get_test_urls()
    await _reset_pg_schema_and_migrate(pg_url)
    engine = create_async_engine(pg_url)
    sf = async_sessionmaker(engine, expire_on_commit=False)
    client = AsyncQdrantClient(url=qd_url, timeout=15, check_compatibility=False)
    cfg = config()
    name = f"test_news08_{uuid4().hex}"
    cfg.qdrant_collection = name
    calls = 0

    def count_query(*args: Any) -> None:
        nonlocal calls
        calls += 1

    try:
        ids = await seed(sf, [8] * 24)
        await ensure_qdrant_collection(client, name)
        await client.upsert(
            name,
            points=[
                PointStruct(
                    id=str(uid), vector={"dense": _unit_vec(3)}, payload={"article_id": str(uid)}
                )
                for uid in ids
            ],
        )
        event.listen(engine.sync_engine, "before_cursor_execute", count_query)
        t = time.perf_counter()
        report = await score_articles(sf, cfg, backfill=True, now=NOW)
        assert report["evaluated"] == 24
        sync = await sync_decisions(sf, cfg, client)
        print(f"Archive: SQL={calls}, synced={sync}, elapsed={time.perf_counter() - t:.3f}s")
        assert sync["synced"] == 24
        assert await mark_backfill_ready(sf, cfg)
        points = await client.retrieve(name, ids=[str(ids[0])], with_payload=True)
        assert points[0].payload and points[0].payload["policy_version"] == "v1"
        svc = NewsRetentionService(cfg, client)
        assert (await svc.apply(sf, now_utc=NOW)).articles_deleted == 20
        assert (await svc.apply(sf, now_utc=NOW)).articles_deleted == 0
        assert (await client.count(name)).count == 4
    finally:
        await client.delete_collection(name)
        await client.close()
        await engine.dispose()


async def test_pg16_v2_single_source_backfill_downgrade_guard_and_shadow_lock(
    tmp_path: Path,
) -> None:
    """Spec 10 Section 5.3 on PG16 + Qdrant: v2 backfill, downgrade block, shadow lock."""
    from src.retention.archive import score_articles
    from src.retention.audit import mark_backfill_ready, sync_decisions
    from src.retention.shadow import run_shadow_observation_tick
    from src.retention.single_source_v2 import V2_DEFAULT_POLICY_VERSION

    pg_url, qd_url = _get_test_urls()
    await _reset_pg_schema_and_migrate(pg_url)
    engine = create_async_engine(pg_url, pool_size=10)
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    client = AsyncQdrantClient(url=qd_url, timeout=15, check_compatibility=False)
    collection = f"omninews_pg_v2_{uuid4().hex[:8]}"
    now = datetime(2026, 12, 28, 12, 15, tzinfo=UTC)
    vec = _unit_vec(21)

    art_30d = uuid4()
    art_14d = uuid4()
    art_7d = uuid4()
    cid_30 = uuid4()
    cid_14 = uuid4()
    cid_7 = uuid4()

    try:
        await ensure_qdrant_collection(client, collection)
        async with sf.begin() as s:
            src = Source(
                id=1,
                slug="vnexpress_sohoa",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.pgv2/rss",
                default_topic="tech_ai",
            )
            s.add(src)
            await s.flush()
            for cid, title in (
                (cid_30, "Cụm báo cáo 30 ngày"),
                (cid_14, "Cụm phỏng vấn 14 ngày"),
                (cid_7, "Cụm tin ngắn 7 ngày"),
            ):
                s.add(
                    EventCluster(
                        id=cid,
                        canonical_title_vi=title,
                        primary_topic="tech_ai",
                        first_seen_at=now - timedelta(days=9),
                        last_updated_at=now - timedelta(days=9),
                        vi_article_count=1,
                        en_article_count=0,
                        centroid_embedding=encode_embedding_bytes(vec),
                    )
                )
            await s.flush()
            s.add_all(
                [
                    Article(
                        id=art_30d,
                        source_id=1,
                        cluster_id=cid_30,
                        canonical_url="https://vne.pgv2/30d",
                        content_hash="a" * 64,
                        lang="vi",
                        title="Báo cáo hạ tầng dữ liệu xanh 2026",
                        clean_content=(
                            "Báo cáo của Ngân hàng Thế giới công bố quý IV/2026 dựa trên khảo sát "
                            "trên 1.200 doanh nghiệp cùng Quyết định 411/2026/QĐ-TTg ghi nhận "
                            "vốn đầu tư tăng 48% lên 2,4 tỷ USD.\n\n"
                            "Nguyên nhân chính là do quy hoạch điện sạch rút ngắn thủ tục dẫn đến "
                            "dòng vốn quốc tế tăng tốc vào trung tâm dữ liệu AI.\n\n"
                            "So với giai đoạn 2022–2024, hiệu suất năng lượng cao hơn 22%. "
                            "Quy định áp dụng đối với toàn bộ trung tâm dữ liệu trên 5 MW."
                        ),
                        published_at=now - timedelta(days=9),
                        topic="tech_ai",
                        chunk_count=1,
                        event_embedding=encode_embedding_bytes(vec),
                    ),
                    Article(
                        id=art_14d,
                        source_id=1,
                        cluster_id=cid_14,
                        canonical_url="https://vne.pgv2/14d",
                        content_hash="b" * 64,
                        lang="vi",
                        title="Phỏng vấn lãnh đạo bán dẫn về chuỗi cung ứng",
                        clean_content=(
                            "Ông Nguyễn Minh Quân, Giám đốc kỹ thuật Tập đoàn FPT Semiconductor, "
                            "cho biết nhu cầu kỹ sư tăng 35% với đầu tư đạt 420 triệu USD cho "
                            "dây chuyền đóng gói phiên bản v2.0.\n\n"
                            "Nguyên nhân cốt lõi là do các nhà máy mở rộng dây chuyền khiến áp lực "
                            "tuyển dụng nhân lực bán dẫn tăng mạnh."
                        ),
                        published_at=now - timedelta(days=9),
                        topic="tech_ai",
                        chunk_count=1,
                        event_embedding=encode_embedding_bytes(vec),
                    ),
                    Article(
                        id=art_7d,
                        source_id=1,
                        cluster_id=cid_7,
                        canonical_url="https://vne.pgv2/7d",
                        content_hash="c" * 64,
                        lang="vi",
                        title="Tin vắn thị trường sáng nay",
                        clean_content="Diễn biến giao dịch buổi sáng khá trầm lắng.",
                        published_at=now - timedelta(days=9),
                        topic="tech_ai",
                        chunk_count=1,
                        event_embedding=encode_embedding_bytes(vec),
                    ),
                ]
            )

        await client.upsert(
            collection,
            points=[
                PointStruct(
                    id=str(uid),
                    vector={"dense": vec, "sparse": SparseVector(indices=[1], values=[1.0])},
                    payload={
                        "article_id": str(uid),
                        "published_at_ts": int((now - timedelta(days=9)).timestamp()),
                    },
                )
                for uid in (art_30d, art_14d, art_7d)
            ],
            wait=True,
        )

        cfg_v2 = Settings(
            _env_file=None,
            app_env="test",
            database_url=pg_url,
            qdrant_url=qd_url,
            qdrant_collection=collection,
            news_retention_policy_version=V2_DEFAULT_POLICY_VERSION,
            news_importance_scoring_enabled=True,
            news_intelligent_retention_enabled=True,
            news_retention_shadow_mode=True,
            news_retention_delete_enabled=False,
        )
        # 1. Backfill & idempotent rerun under v2-single-source-01
        r1 = await score_articles(sf, cfg_v2, backfill=True, now=now)
        r2 = await score_articles(sf, cfg_v2, backfill=True, now=now)
        assert r1["evaluated"] == 3 and r2["evaluated"] == 0
        sync = await sync_decisions(sf, cfg_v2, client)
        assert sync["synced"] == 3 and sync["deferred"] == 0
        assert await mark_backfill_ready(sf, cfg_v2) is True

        # 2. Shadow observation tick verifies zero deletes, exact reconciliation & T0 baseline
        baseline_file = tmp_path / "t0_baseline.json"
        log_file = tmp_path / "shadow.jsonl"
        tick1 = await run_shadow_observation_tick(
            sf,
            cfg_v2,
            qdrant_client=client,
            now_utc=now,
            git_sha="testsha",
            read_only=True,
            log_path=log_file,
            baseline_out_path=baseline_file,
        )
        assert tick1["healthy"] is True
        assert tick1["eligible_deletion_candidates"] == 1  # only art_7d!
        assert tick1["reconciliation_mismatch"] == 0

        # 3. Forced misconfig (shadow_mode=True & delete_enabled=True) -> 0 PG/Qdrant deletes!
        misconfig = cfg_v2.model_copy(update={"news_retention_delete_enabled": True})
        svc_mis = NewsRetentionService(settings=misconfig, qdrant_client=client)
        rep_mis = await svc_mis.apply(sf, now_utc=now)
        assert rep_mis.articles_deleted == 0
        assert (await client.count(collection, exact=True)).count == 3

        # 4. Simulated clock at Day 14 & Day 30: protected articles survive until their deadlines!
        day14_tick = await run_shadow_observation_tick(
            sf,
            cfg_v2,
            qdrant_client=client,
            now_utc=now + timedelta(days=5),  # article age = 14d exact (still kept!)
            git_sha="testsha",
            read_only=True,
            baseline_in_path=baseline_file,
        )
        assert day14_tick["eligible_deletion_candidates"] == 1  # art_14d & art_30d protected!
        assert day14_tick["lost_articles"] == 0 and day14_tick["lost_qdrant_points"] == 0

        day15_tick = await run_shadow_observation_tick(
            sf,
            cfg_v2,
            qdrant_client=client,
            # article age = 15d -> art_14d now eligible, art_30d kept
            now_utc=now + timedelta(days=6),
            git_sha="testsha",
            read_only=True,
            baseline_in_path=baseline_file,
        )
        assert day15_tick["eligible_deletion_candidates"] == 2
        assert await _count_session_advisory_locks(pg_url) == 0
    finally:
        with contextlib.suppress(Exception):
            await client.delete_collection(collection_name=collection)
        await client.close()
        await engine.dispose()
