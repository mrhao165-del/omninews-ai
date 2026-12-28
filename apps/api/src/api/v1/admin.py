import asyncio
import secrets

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Request, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.dependencies import get_ingest_lock
from src.api.v1.schemas import AdminIngestRequest
from src.core.config import get_settings
from src.core.read_cache import invalidate_read_caches
from src.db.models import Source
from src.db.seed_sources import seed_default_sources
from src.db.session import get_db_session
from src.ingestion.lease import (
    finalize_ingestion_lease,
    release_aborted_ingestion_lease,
    try_acquire_ingestion_lease,
)
from src.ingestion.pipeline import AsyncIngestionPipeline
from src.ingestion.scheduler import BackgroundIngestionScheduler
from src.ingestion.schemas import IngestionBatchReport

router = APIRouter(prefix="/admin", tags=["Admin"])


@router.post(
    "/ingest",
    response_model=IngestionBatchReport,
    summary="Trigger protected cross-lingual RSS ingestion batch",
)
async def trigger_admin_ingest(
    request: Request,
    payload: AdminIngestRequest = Body(default_factory=AdminIngestRequest),  # noqa: B008
    x_ingest_secret: str | None = Header(default=None, alias="X-Ingest-Secret"),
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
    ingest_lock: asyncio.Lock = Depends(get_ingest_lock),  # noqa: B008
) -> IngestionBatchReport:
    """Authenticate cron/admin triggers with constant-time secret comparison and run ingestion."""
    settings = get_settings()
    expected = settings.effective_ingest_secret
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="INGEST_SECRET is not configured on the server.",
        )

    provided = (x_ingest_secret or "").strip()
    if not provided or not secrets.compare_digest(
        provided.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Ingest-Secret header.",
        )

    if ingest_lock.locked():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An ingestion run is already in progress.",
        )

    lease_ttl_sec = max(int(settings.auto_ingest_timeout_sec) + 30, 390)
    async with ingest_lock:
        lease_run_id = await try_acquire_ingestion_lease(session, lease_ttl_sec=lease_ttl_sec)
        if lease_run_id is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An ingestion run is already in progress on another worker.",
            )
        try:
            total_sources = int((await session.scalar(select(func.count(Source.id)))) or 0)
            if total_sources == 0:
                await seed_default_sources(session)

            pipeline = AsyncIngestionPipeline(settings=settings)
            report = await asyncio.wait_for(
                pipeline.run(
                    session,
                    run_id=lease_run_id,
                    max_per_source=payload.max_per_source,
                    max_new_articles=payload.max_new_articles,
                    respect_schedule=payload.respect_schedule,
                    force=payload.force,
                ),
                timeout=settings.auto_ingest_timeout_sec,
            )
            await finalize_ingestion_lease(session, lease_run_id, report=report)
            scheduler = getattr(request.app.state, "ingestion_scheduler", None)
            if isinstance(scheduler, BackgroundIngestionScheduler):
                scheduler.record_external_report(report)
            invalidate_read_caches()
            return report
        except TimeoutError as exc:
            await release_aborted_ingestion_lease(
                session,
                lease_run_id,
                error_message="TimeoutError: admin ingestion exceeded timeout budget",
            )
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Ingestion run exceeded server timeout budget.",
            ) from exc
        except BaseException as exc:
            await release_aborted_ingestion_lease(
                session,
                lease_run_id,
                error_message=f"{type(exc).__name__}: {exc}",
            )
            raise
