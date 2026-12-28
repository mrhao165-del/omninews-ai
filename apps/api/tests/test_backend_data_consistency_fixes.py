"""Regression tests for independent backend data consistency fixes (AUDIT-02 / AUDIT-07)."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.core.config import Settings
from src.db.base import Base
from src.db.models import Article, ArticleEntity, Entity, Source
from src.ingestion.pipeline import AsyncIngestionPipeline
from src.ingestion.schemas import IngestionBatchReport


@pytest.mark.asyncio
async def test_prune_failed_orphan_articles_cleans_unreferenced_entities_and_preserves_shared() -> (
    None
):
    """AUDIT-02: Pruning failed articles removes newly orphaned entities without hurting shared."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    now = datetime.now(UTC)
    good_art_id = uuid4()
    failed_art_id = uuid4()

    try:
        async with sf() as session:
            src = Source(
                slug="consistency-src",
                name="Consistency Src",
                lang="en",
                feed_url="https://consistency.example/rss",
                default_topic="tech_ai",
            )
            session.add(src)
            await session.flush()

            e_shared = Entity(
                canonical_name="NVIDIA", normalized_key="nvidia", entity_type="organization"
            )
            e_orphan = Entity(
                canonical_name="Orphan Corp",
                normalized_key="orphan_corp",
                entity_type="organization",
            )
            session.add_all([e_shared, e_orphan])
            await session.flush()

            session.add_all(
                [
                    Article(
                        id=good_art_id,
                        source_id=src.id,
                        canonical_url="https://consistency.example/good",
                        content_hash="a" * 64,
                        lang="en",
                        title="Good article about NVIDIA",
                        clean_content="Good content about NVIDIA chips.",
                        published_at=now,
                        topic="tech_ai",
                        sentiment_label="positive",
                        sentiment_score=0.9,
                        chunk_count=2,
                    ),
                    Article(
                        id=failed_art_id,
                        source_id=src.id,
                        canonical_url="https://consistency.example/failed",
                        content_hash="b" * 64,
                        lang="en",
                        title="Failed clustering article about NVIDIA and Orphan Corp",
                        clean_content="Failed content mentioning NVIDIA and Orphan Corp.",
                        published_at=now,
                        topic="tech_ai",
                        sentiment_label="neutral",
                        sentiment_score=0.5,
                        chunk_count=1,
                        cluster_id=None,
                    ),
                ]
            )
            await session.flush()

            session.add_all(
                [
                    ArticleEntity(
                        article_id=good_art_id,
                        entity_id=e_shared.id,
                        mention_text="NVIDIA",
                        confidence=0.95,
                    ),
                    ArticleEntity(
                        article_id=failed_art_id,
                        entity_id=e_shared.id,
                        mention_text="NVIDIA",
                        confidence=0.95,
                    ),
                    ArticleEntity(
                        article_id=failed_art_id,
                        entity_id=e_orphan.id,
                        mention_text="Orphan Corp",
                        confidence=0.91,
                    ),
                ]
            )
            await session.commit()

            pipeline = AsyncIngestionPipeline(settings=Settings(_env_file=None, qdrant_url=""))
            report = IngestionBatchReport(
                run_id=str(uuid4()), status="completed", articles_inserted=1
            )
            await pipeline._prune_failed_orphan_articles(
                session,
                [failed_art_id],
                enrich_errors=set(),
                require_cluster=True,
                report=report,
            )
            await session.commit()

        async with sf() as verify_sess:
            remaining_articles = list((await verify_sess.scalars(select(Article.id))).all())
            remaining_keys = list((await verify_sess.scalars(select(Entity.normalized_key))).all())
            link_cnt = int(
                (await verify_sess.scalar(select(func.count(ArticleEntity.article_id)))) or 0
            )
            assert remaining_articles == [good_art_id]
            assert remaining_keys == ["nvidia"]
            assert link_cnt == 1
    finally:
        await engine.dispose()
