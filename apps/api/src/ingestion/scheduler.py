import asyncio
import contextlib
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import structlog
from pydantic import BaseModel, Field
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.config import Settings
from src.core.read_cache import invalidate_read_caches
from src.db.models import Source
from src.db.seed_sources import seed_default_sources
from src.db.session import get_session_factory
from src.ingestion.pipeline import AsyncIngestionPipeline
from src.ingestion.schemas import IngestionBatchReport

logger = structlog.get_logger(__name__)
_PG_INGEST_ADVISORY_LOCK_KEY = 738291041


class AutoIngestStatus(BaseModel):
    """Live telemetry snapshot of the periodic background ingestion scheduler."""

    enabled: bool = False
    running: bool = False
    interval_minutes: int = 15
    next_run_at: str | None = None
    last_run_at: str | None = None
    last_run_id: str | None = None
    last_status: str | None = None
    last_inserted: int = 0
    last_rejected: int = 0
    last_rejection_reasons: dict[str, int] = Field(default_factory=dict)
    last_error: str | None = None


class BackgroundIngestionScheduler:
    """Asyncio background loop executing periodic quality-gated news ingestion safely."""

    def __init__(
        self,
        settings: Settings,
        ingest_lock: asyncio.Lock,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        pipeline_factory: Callable[[Settings], AsyncIngestionPipeline] | None = None,
    ) -> None:
        self.settings = settings
        self.ingest_lock = ingest_lock
        self._session_factory = session_factory
        self._pipeline_factory = pipeline_factory or (
            lambda cfg: AsyncIngestionPipeline(settings=cfg)
        )
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

        self._running = False
        self._next_run_at: str | None = None
        self._last_run_at: str | None = None
        self._last_run_id: str | None = None
        self._last_status: str | None = None
        self._last_inserted = 0
        self._last_rejected = 0
        self._last_rejection_reasons: dict[str, int] = {}
        self._last_error: str | None = None
        self._consecutive_failures = 0

    def snapshot(self) -> AutoIngestStatus:
        """Return current non-blocking status snapshot for /api/v1/system/health."""
        return AutoIngestStatus(
            enabled=self.settings.should_run_auto_ingest,
            running=self._running or self.ingest_lock.locked(),
            interval_minutes=self.settings.auto_ingest_interval_minutes,
            next_run_at=self._next_run_at,
            last_run_at=self._last_run_at,
            last_run_id=self._last_run_id,
            last_status=self._last_status,
            last_inserted=self._last_inserted,
            last_rejected=self._last_rejected,
            last_rejection_reasons=dict(self._last_rejection_reasons),
            last_error=self._last_error,
        )

    def record_external_report(self, report: IngestionBatchReport) -> None:
        """Sync telemetry when ingestion is manually triggered via POST /api/v1/admin/ingest."""
        self._last_run_at = datetime.now(UTC).isoformat()
        self._last_run_id = report.run_id
        self._last_status = report.status
        self._last_inserted = report.articles_inserted
        self._last_rejected = report.rejected_short_or_invalid
        self._last_rejection_reasons = dict(report.rejection_reasons)
        self._last_error = None

    def start(self) -> None:
        """Start the periodic scheduler loop if enabled and not already running."""
        if not self.settings.should_run_auto_ingest or self._task is not None:
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="omninews-auto-ingest")
        logger.info(
            "auto_ingest_scheduler_started",
            interval_minutes=self.settings.auto_ingest_interval_minutes,
            startup_delay_sec=self.settings.auto_ingest_startup_delay_sec,
        )

    async def stop(self) -> None:
        """Cancel and cleanly await the background scheduler loop during shutdown."""
        self._stop_event.set()
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None
        self._next_run_at = None
        logger.info("auto_ingest_scheduler_stopped")

    async def _sleep_or_stop(self, seconds: float) -> bool:
        if seconds <= 0:
            return not self._stop_event.is_set()
        next_dt = datetime.now(UTC) + timedelta(seconds=seconds)
        self._next_run_at = next_dt.isoformat()
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=seconds)
            return False
        except TimeoutError:
            return True

    async def _run_loop(self) -> None:
        try:
            should_continue = await self._sleep_or_stop(
                float(self.settings.auto_ingest_startup_delay_sec)
            )
            while should_continue and not self._stop_event.is_set():
                await self.run_once(
                    respect_schedule=True,
                    max_per_source=self.settings.auto_ingest_max_per_source,
                    max_new_articles=self.settings.auto_ingest_max_new_articles,
                )
                base_wait = float(self.settings.auto_ingest_interval_minutes * 60)
                if self._consecutive_failures > 0:
                    wait_sec = min(base_wait, float(60 * (2 ** min(self._consecutive_failures, 4))))
                else:
                    wait_sec = base_wait
                should_continue = await self._sleep_or_stop(wait_sec)
        except asyncio.CancelledError:
            raise

    async def run_once(
        self,
        *,
        respect_schedule: bool = True,
        max_per_source: int = 12,
        max_new_articles: int | None = None,
        force: bool = False,
    ) -> IngestionBatchReport | None:
        """Run one isolated ingestion pass protected by asyncio + PostgreSQL advisory locks."""
        if self.ingest_lock.locked():
            logger.info("auto_ingest_skipped_lock_busy")
            return None

        factory = self._session_factory or get_session_factory()
        async with self.ingest_lock:
            self._running = True
            self._next_run_at = None
            advisory_acquired = False
            is_pg = False

            try:
                async with factory() as session:
                    dialect = (
                        session.bind.dialect.name if session.bind is not None else "postgresql"
                    )
                    is_pg = dialect == "postgresql"
                    if is_pg:
                        advisory_acquired = bool(
                            await session.scalar(
                                text("SELECT pg_try_advisory_lock(:key)").bindparams(
                                    key=_PG_INGEST_ADVISORY_LOCK_KEY
                                )
                            )
                        )
                        if not advisory_acquired:
                            logger.info("auto_ingest_skipped_pg_advisory_lock_busy")
                            return None

                    try:
                        total_sources = int(
                            (await session.scalar(select(func.count(Source.id)))) or 0
                        )
                        if total_sources == 0:
                            await seed_default_sources(session)

                        pipeline = self._pipeline_factory(self.settings)
                        report = await asyncio.wait_for(
                            pipeline.run(
                                session,
                                max_per_source=max_per_source,
                                max_new_articles=max_new_articles,
                                respect_schedule=respect_schedule,
                                force=force,
                            ),
                            timeout=self.settings.auto_ingest_timeout_sec,
                        )
                        self._consecutive_failures = 0
                        self.record_external_report(report)
                        invalidate_read_caches()
                        logger.info(
                            "auto_ingest_cycle_finished",
                            run_id=report.run_id,
                            status=report.status,
                            inserted=report.articles_inserted,
                            rejected=report.rejected_short_or_invalid,
                            duplicates=report.duplicates_skipped,
                        )
                        return report
                    finally:
                        if is_pg and advisory_acquired:
                            with contextlib.suppress(Exception):
                                await session.execute(
                                    text("SELECT pg_advisory_unlock(:key)").bindparams(
                                        key=_PG_INGEST_ADVISORY_LOCK_KEY
                                    )
                                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._consecutive_failures += 1
                self._last_run_at = datetime.now(UTC).isoformat()
                self._last_status = "failed"
                self._last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("auto_ingest_cycle_failed", error=self._last_error)
                return None
            finally:
                self._running = False
