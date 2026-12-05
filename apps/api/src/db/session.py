from collections.abc import AsyncIterator
from functools import lru_cache

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.core.config import get_settings


@lru_cache
def get_engine() -> AsyncEngine:
    """Create and cache the async SQLAlchemy engine."""
    settings = get_settings()
    use_pooler_mode = settings.should_disable_prepared_statements
    connect_args: dict[str, int] = (
        {"statement_cache_size": 0, "prepared_statement_cache_size": 0} if use_pooler_mode else {}
    )
    return create_async_engine(
        settings.database_url,
        # Skip extra SELECT 1 round-trip on high-RTT cloud poolers (Supavisor manages liveness).
        pool_pre_ping=not use_pooler_mode,
        pool_recycle=240,
        pool_size=10,
        max_overflow=10,
        connect_args=connect_args,
    )


@lru_cache
def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Create and cache the async session factory."""
    return async_sessionmaker(
        bind=get_engine(),
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


async def get_db_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding an async database session."""
    factory = get_session_factory()
    async with factory() as session:
        yield session
