from collections.abc import AsyncIterator
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.db.base import Base
from src.db.models import IngestionRun, Source
from src.db.seed_sources import DEFAULT_SOURCES, seed_default_sources
from src.db.session import get_db_session
from src.main import app


@pytest.mark.asyncio
async def test_seed_sources_and_health_endpoint_rate_bounds() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        session.add(
            Source(
                slug="legacy_removed_feed",
                name="Legacy Feed",
                lang="en",
                feed_url="https://legacy.invalid/rss.xml",
                feed_type="rss_trafilatura",
                default_topic="world",
                is_active=True,
            )
        )
        await session.commit()
        count1 = await seed_default_sources(session)
        count2 = await seed_default_sources(session)
        assert count1 == len(DEFAULT_SOURCES) == 12
        assert count2 == 12
        stale = await session.scalar(select(Source).where(Source.slug == "legacy_removed_feed"))
        assert stale is not None
        assert stale.is_active is False

        # Verify all 4 canonical topics are present in DEFAULT_SOURCES
        seeded_topics = {row["default_topic"] for row in DEFAULT_SOURCES}
        assert seeded_topics == {"tech_ai", "finance_macro", "business", "world"}

        # Simulate a duplicate-heavy Pass 2 run (skipped=97, fetched=2, failed=2)
        session.add(
            IngestionRun(
                started_at=datetime.now(UTC),
                finished_at=datetime.now(UTC),
                status="completed",
                sources_attempted=12,
                sources_succeeded=12,
                candidates_discovered=100,
                candidates_fetched=2,
                articles_inserted=0,
                duplicates_skipped=98,
                extraction_failures=1,
                rejected_short_or_invalid=0,
                duration_ms=4200.0,
            )
        )
        await session.commit()

    async def override_db() -> AsyncIterator[AsyncSession]:
        async with factory() as s:
            yield s

    app.dependency_overrides[get_db_session] = override_db
    mock_qdrant_info = {
        "exists": True,
        "collection_name": "omninews_chunks_v1",
        "status": "green",
        "vectors": ["dense"],
        "sparse_vectors": ["sparse"],
        "payload_indexes": [
            "cluster_id",
            "entities_normalized",
            "lang",
            "published_at_ts",
            "sentiment_label",
            "topic",
        ],
        "payload_index_types": {
            "cluster_id": "uuid",
            "entities_normalized": "keyword",
            "lang": "keyword",
            "published_at_ts": "integer",
            "sentiment_label": "keyword",
            "topic": "keyword",
        },
        "points_count": 0,
    }

    try:
        with patch(
            "src.main.inspect_qdrant_collection",
            new=AsyncMock(return_value=mock_qdrant_info),
        ):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                resp = await client.get("/api/v1/system/health")
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["postgres_connected"] is True
    assert data["active_sources"] == 12
    assert data["qdrant"]["payload_index_types"]["cluster_id"] == "uuid"
    # Rate must be bounded in [0.0, 1.0] (1/2 = 0.5), NOT (0 + 98)/2 = 49.0!
    assert data["last_ingestion"]["parse_success_rate"] == 0.5

    await engine.dispose()
