"""Transaction-pooler-safe cross-container ingestion lease using PostgreSQL xact advisory locks.

Replaces session-level ``pg_try_advisory_lock`` / ``pg_advisory_unlock`` (unsafe across
commits on Supavisor/PgBouncer transaction pooling port 6543) with a short atomic transaction:

1. Acquire transaction-scoped ``pg_try_advisory_xact_lock`` (PostgreSQL only; auto-released on
   commit/rollback so pooled backend connections are never pinned).
2. Expire any stale ``ingestion_runs`` rows stuck in ``running`` past ``lease_ttl_sec``.
3. If an active ``running`` lease still exists, abort cleanly and return ``None``.
4. Otherwise insert a new ``IngestionRun(id=run_id, status="running", started_at=now)`` and
   commit immediately so the lock is released while the lease remains visible across containers.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import structlog
from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import IngestionRun
from src.ingestion.schemas import IngestionBatchReport

logger = structlog.get_logger(__name__)
PG_INGEST_XACT_LOCK_KEY = 738291041


def _utc_now() -> datetime:
    return datetime.now(UTC)


async def try_acquire_ingestion_lease(
    session: AsyncSession,
    *,
    lease_ttl_sec: int = 390,
    now_utc: datetime | None = None,
) -> UUID | None:
    """Atomically claim a cross-container ingestion lease or return ``None`` if busy."""
    now = now_utc.astimezone(UTC) if now_utc is not None else _utc_now()
    stale_cutoff = now - timedelta(seconds=max(30, lease_ttl_sec))
    dialect = session.bind.dialect.name if session.bind is not None else "postgresql"

    if dialect == "postgresql":
        acquired = bool(
            await session.scalar(
                text("SELECT pg_try_advisory_xact_lock(:key)").bindparams(
                    key=PG_INGEST_XACT_LOCK_KEY
                )
            )
        )
        if not acquired:
            await session.rollback()
            return None

    # Auto-recover leases abandoned by crashed containers past TTL
    await session.execute(
        update(IngestionRun)
        .where(
            IngestionRun.status == "running",
            IngestionRun.started_at < stale_cutoff,
        )
        .values(
            status="failed",
            finished_at=now,
            error_details={"_lease": "Expired stale running ingestion lease after TTL"},
        )
    )

    active_run_id = await session.scalar(
        select(IngestionRun.id)
        .where(
            IngestionRun.status == "running",
            IngestionRun.started_at >= stale_cutoff,
        )
        .limit(1)
    )
    if active_run_id is not None:
        await session.commit()
        return None

    run_id = uuid4()
    session.add(
        IngestionRun(
            id=run_id,
            started_at=now,
            finished_at=None,
            status="running",
            error_details={},
        )
    )
    await session.commit()
    return run_id


async def finalize_ingestion_lease(
    session: AsyncSession,
    run_id: UUID,
    *,
    report: IngestionBatchReport,
    now_utc: datetime | None = None,
) -> None:
    """Ensure a leased ``IngestionRun`` row transitions out of ``running`` even if mocked."""
    now = now_utc.astimezone(UTC) if now_utc is not None else _utc_now()
    row = await session.get(IngestionRun, run_id)
    if row is None or row.status != "running":
        return

    persisted_errors: dict[str, Any] = dict(report.source_errors)
    if report.rejection_reasons:
        persisted_errors["_rejection_reasons"] = dict(report.rejection_reasons)

    row.finished_at = now
    row.status = report.status
    row.sources_attempted = report.sources_attempted
    row.sources_succeeded = report.sources_succeeded
    row.candidates_discovered = report.candidates_discovered
    row.candidates_fetched = report.candidates_fetched
    row.articles_inserted = report.articles_inserted
    row.duplicates_skipped = report.duplicates_skipped
    row.extraction_failures = report.extraction_failures
    row.rejected_short_or_invalid = report.rejected_short_or_invalid
    row.duration_ms = report.duration_seconds * 1000.0
    row.error_details = persisted_errors
    await session.commit()


async def release_aborted_ingestion_lease(
    session: AsyncSession,
    run_id: UUID,
    *,
    error_message: str,
    now_utc: datetime | None = None,
) -> None:
    """Mark an interrupted or timed-out ingestion lease as ``failed`` immediately."""
    now = now_utc.astimezone(UTC) if now_utc is not None else _utc_now()
    try:
        await session.rollback()
        row = await session.get(IngestionRun, run_id)
        if row is not None and row.status == "running":
            row.status = "failed"
            row.finished_at = now
            row.error_details = {"_lease_abort": error_message[:300]}
            await session.commit()
    except Exception as exc:
        logger.warning("ingestion_lease_release_failed", run_id=str(run_id), error=str(exc))
