"""PostgreSQL is authoritative for older news, even after a vector match."""

from datetime import datetime, timedelta
from uuid import UUID

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.config import Settings
from src.core.retention import ensure_utc, parse_iso_utc_or_none
from src.db.models import Article
from src.db.models import ArticleRetentionDecision as Decision
from src.db.session import get_session_factory
from src.retrieval.schemas import RetrievedSource, SearchScopeDays

ArchiveKey = tuple[str, str, int]
ARCHIVE_TIERS = ("important", "high_value")
logger = structlog.get_logger(__name__)


async def verified_archive_keys(
    article_ids: set[str],
    *,
    settings: Settings,
    now: datetime,
    scope: SearchScopeDays,
    session_factory: async_sessionmaker[AsyncSession] | None,
) -> set[ArchiveKey]:
    if not article_ids or not settings.news_archive_search_enabled or scope not in (14, 30):
        return set()
    ids = []
    for value in article_ids:
        try:
            ids.append(UUID(value))
        except ValueError:
            continue
    if not ids:
        return set()
    stmt = (
        select(Article.id, Article.canonical_url, Article.published_at)
        .join(Decision, Decision.article_id == Article.id)
        .where(
            Article.id.in_(ids),
            Article.published_at >= now - timedelta(days=scope),
            Decision.policy_version == settings.news_retention_policy_version,
            Decision.retention_tier.in_(ARCHIVE_TIERS),
            Decision.importance_score.is_not(None),
            Decision.finalized.is_(True),
            Decision.sync_status == "completed",
            Decision.retain_until >= now,
        )
    )
    try:
        factory = session_factory or get_session_factory()
        async with factory() as session:
            rows = (await session.execute(stmt)).all()
        return {(str(aid), url, int(ensure_utc(pub).timestamp())) for aid, url, pub in rows}
    except Exception as exc:
        logger.warning("archive_verification_failed", error_type=type(exc).__name__)
        return set()


async def verified_sources(
    sources: list[RetrievedSource],
    *,
    settings: Settings,
    now: datetime,
    scope: SearchScopeDays,
    session_factory: async_sessionmaker[AsyncSession] | None,
) -> list[RetrievedSource]:
    """Keep only current evidence. Never widen web fallback or remap existing citations."""
    cutoff = now - timedelta(days=min(7, settings.news_retention_days))
    fresh: set[int] = set()
    older: dict[int, ArchiveKey] = {}
    for idx, src in enumerate(sources):
        pub = parse_iso_utc_or_none(src.published_at)
        if pub is not None and pub >= cutoff:
            fresh.add(idx)
        elif pub is not None and src.origin == "local_qdrant":
            older[idx] = (src.article_id, src.url, int(pub.timestamp()))
    valid = await verified_archive_keys(
        {k[0] for k in older.values()},
        settings=settings,
        now=now,
        scope=scope,
        session_factory=session_factory,
    )
    return [s for i, s in enumerate(sources) if i in fresh or older.get(i) in valid]
