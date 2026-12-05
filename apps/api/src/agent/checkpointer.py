import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from src.core.config import Settings, get_settings

_ASYNCPG_ONLY_PARAMS = frozenset({"prepared_statement_cache_size", "statement_cache_size"})

OMNINEWS_MSGPACK_ALLOWLIST: tuple[tuple[str, ...], ...] = (
    ("src.retrieval.schemas", "QueryPlan"),
    ("src.retrieval.schemas", "SearchFilters"),
    ("src.retrieval.schemas", "RetrievedSource"),
    ("src.retrieval.schemas", "RetrievalTelemetry"),
    ("src.agent.state", "GraderDecision"),
    ("src.agent.state", "ValidationReport"),
    ("langchain_core.messages.human", "HumanMessage"),
    ("langchain_core.messages.ai", "AIMessage"),
    ("langchain_core.messages.ai", "AIMessageChunk"),
    ("langchain_core.messages.system", "SystemMessage"),
    ("langchain_core.messages.tool", "ToolMessage"),
    ("uuid", "UUID"),
)


def ensure_windows_selector_event_loop() -> None:
    """Use SelectorEventLoop on Windows because psycopg3 async rejects ProactorEventLoop."""
    if sys.platform == "win32":
        policy_cls = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
        if policy_cls is not None and not isinstance(asyncio.get_event_loop_policy(), policy_cls):
            asyncio.set_event_loop_policy(policy_cls())


def sqlalchemy_url_to_psycopg_dsn(database_url: str) -> str:
    """Convert SQLAlchemy asyncpg/psycopg URLs into libpq-compatible psycopg DSNs."""
    dsn = database_url.strip()
    for prefix in ("postgresql+asyncpg://", "postgresql+psycopg://"):
        if dsn.startswith(prefix):
            dsn = "postgresql://" + dsn.removeprefix(prefix)
            break

    parts = urlsplit(dsn)
    if parts.query:
        filtered_q = [
            (k, v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if k not in _ASYNCPG_ONLY_PARAMS
        ]
        dsn = urlunsplit(parts._replace(query=urlencode(filtered_q)))
    return dsn


def build_omninews_serde() -> JsonPlusSerializer:
    """Create strict msgpack serializer explicitly allowlisting OmniNews state models."""
    return JsonPlusSerializer(allowed_msgpack_modules=OMNINEWS_MSGPACK_ALLOWLIST)


def create_memory_checkpointer() -> MemorySaver:
    """Create isolated in-memory checkpointer with identical serialization semantics."""
    return MemorySaver(serde=build_omninews_serde())


@asynccontextmanager
async def open_postgres_checkpointer(
    settings: Settings | None = None,
    *,
    max_size: int = 6,
) -> AsyncIterator[AsyncPostgresSaver]:
    """Open PgBouncer-safe AsyncConnectionPool and yield a migrated AsyncPostgresSaver."""
    ensure_windows_selector_event_loop()
    cfg = settings or get_settings()
    dsn = sqlalchemy_url_to_psycopg_dsn(cfg.database_url)
    serde = build_omninews_serde()

    pool = cast(
        AsyncConnectionPool[AsyncConnection[dict[str, Any]]],
        AsyncConnectionPool(
            conninfo=dsn,
            min_size=1,
            max_size=max_size,
            open=False,
            kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row},
        ),
    )
    try:
        await pool.open(wait=True, timeout=15.0)
        saver = AsyncPostgresSaver(conn=pool, serde=serde)
        await saver.setup()
        yield saver
    finally:
        await pool.close()
