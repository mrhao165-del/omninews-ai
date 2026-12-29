"""Shared completed backfill for tests exercising standard-tier cleanup."""

from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import Article, ArticleRetentionDecision, RetentionLog


async def seed_standard_backfill(session: AsyncSession, evaluated_at: datetime) -> None:
    await session.flush()
    rows = await session.execute(select(Article.id, Article.published_at))
    session.add_all(
        ArticleRetentionDecision(
            article_id=article_id,
            importance_score=20,
            retention_tier="standard",
            score_breakdown={"novelty": 20},
            decision_reasons=["below_threshold"],
            retain_until=published_at + timedelta(days=7),
            evaluated_at=evaluated_at,
            policy_version="v1",
            is_cluster_representative=False,
            sync_status="completed",
            finalized=True,
        )
        for article_id, published_at in rows
    )
    session.add(RetentionLog(kind="backfill", checkpoint="backfill:v1", policy_version="v1"))
