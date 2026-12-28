"""Regression tests for B-01..B-06 ingestion reliability fixes."""

from __future__ import annotations

import asyncio
import pathlib
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.core.config import Settings, get_settings
from src.db.base import Base
from src.db.models import IngestionRun
from src.db.session import get_db_session
from src.ingestion.lease import (
    finalize_ingestion_lease,
    release_aborted_ingestion_lease,
    try_acquire_ingestion_lease,
)
from src.ingestion.schemas import IngestionBatchReport
from src.main import app

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def test_b01_b02_b03_cron_ingest_workflow_limits_and_timeout() -> None:
    """B-01..B-03: cron-ingest.yml caps max_per_source=4, max_new_articles=8, max-time=370."""
    wf = (_REPO_ROOT / ".github" / "workflows" / "cron-ingest.yml").read_text(encoding="utf-8")
    assert 'default: "4"' in wf
    assert "max_new_articles:" in wf
    assert 'default: "8"' in wf
    assert '"max_new_articles":%s' in wf
    assert "--max-time 370" in wf


def test_b04_scheduler_no_session_level_advisory_locks() -> None:
    """B-04: scheduler.py must never use session-level pg_try_advisory_lock across commits."""
    sched_src = (_REPO_ROOT / "apps" / "api" / "src" / "ingestion" / "scheduler.py").read_text(
        encoding="utf-8"
    )
    assert "pg_try_advisory_lock" not in sched_src
    assert "pg_advisory_unlock" not in sched_src

    lease_src = (_REPO_ROOT / "apps" / "api" / "src" / "ingestion" / "lease.py").read_text(
        encoding="utf-8"
    )
    assert "pg_try_advisory_xact_lock" in lease_src


def test_b06_modal_scheduled_ingest_exists_and_defaults_disabled() -> None:
    """B-06: Modal scheduled ingest function is decoupled from ASGI scaledown_window."""
    modal_src = (_REPO_ROOT / "infra" / "modal_app.py").read_text(encoding="utf-8")
    assert "def run_scheduled_auto_ingest" in modal_src
    assert "modal_cron_ingest_enabled" in modal_src
    assert Settings(_env_file=None).modal_cron_ingest_enabled is False


@pytest.mark.asyncio
async def test_b04_b05_cross_container_lease_and_ttl_recovery() -> None:
    """B-04/B-05: Active lease blocks concurrent workers; expired TTL leases auto-recover."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    t0 = datetime(2026, 12, 28, 12, 0, 0, tzinfo=UTC)
    try:
        # Container A claims lease
        async with sf() as s1:
            lease_a = await try_acquire_ingestion_lease(s1, lease_ttl_sec=390, now_utc=t0)
            assert lease_a is not None

        # Container B attempts concurrently within TTL -> denied (None)
        async with sf() as s2:
            lease_b = await try_acquire_ingestion_lease(
                s2, lease_ttl_sec=390, now_utc=t0 + timedelta(seconds=60)
            )
            assert lease_b is None

        # Container B attempts after TTL expires (simulated crash of Container A) -> succeeds!
        async with sf() as s3:
            lease_c = await try_acquire_ingestion_lease(
                s3, lease_ttl_sec=390, now_utc=t0 + timedelta(seconds=420)
            )
            assert lease_c is not None
            assert lease_c != lease_a

            old_row = await s3.get(IngestionRun, lease_a)
            assert old_row is not None
            assert old_row.status == "failed"

            await finalize_ingestion_lease(
                s3,
                lease_c,
                report=IngestionBatchReport(
                    run_id=str(lease_c), status="completed", articles_inserted=2
                ),
                now_utc=t0 + timedelta(seconds=450),
            )

        # After finalization, new lease succeeds immediately
        async with sf() as s4:
            lease_d = await try_acquire_ingestion_lease(
                s4, lease_ttl_sec=390, now_utc=t0 + timedelta(seconds=455)
            )
            assert lease_d is not None
            await release_aborted_ingestion_lease(
                s4, lease_d, error_message="Simulated abort", now_utc=t0 + timedelta(seconds=460)
            )
            aborted = await s4.get(IngestionRun, lease_d)
            assert aborted is not None
            assert aborted.status == "failed"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_b05_admin_ingest_returns_409_when_other_container_holds_db_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B-05: POST /api/v1/admin/ingest returns 409 even when local asyncio.Lock is free."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    monkeypatch.setenv("INGEST_SECRET", "super-secret-multi-container-token")
    get_settings.cache_clear()

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with sf() as s:
            yield s

    app.dependency_overrides[get_db_session] = _override_db
    app.state.ingest_lock = asyncio.Lock()

    try:
        # Simulate another container holding an active running lease in DB
        async with sf() as s_other:
            other_lease = await try_acquire_ingestion_lease(s_other, lease_ttl_sec=390)
            assert other_lease is not None

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # Local asyncio.Lock is unlocked, but DB lease is held -> must return 409!
            r_busy = await client.post(
                "/api/v1/admin/ingest",
                headers={"X-Ingest-Secret": "super-secret-multi-container-token"},
            )
            assert r_busy.status_code == 409

            # Once the other container releases its lease, admin ingest succeeds
            async with sf() as s_done:
                await finalize_ingestion_lease(
                    s_done,
                    other_lease,
                    report=IngestionBatchReport(run_id=str(other_lease), status="completed"),
                )

            fake_report = IngestionBatchReport(
                run_id="00000000-0000-4000-8000-000000000001",
                status="completed",
                articles_inserted=1,
            )
            with patch(
                "src.api.v1.admin.AsyncIngestionPipeline.run",
                new=AsyncMock(return_value=fake_report),
            ):
                r_ok = await client.post(
                    "/api/v1/admin/ingest",
                    headers={"X-Ingest-Secret": "super-secret-multi-container-token"},
                )
            assert r_ok.status_code == 200

            # Verify no running leases left dangling after completion
            async with sf() as s_check:
                running_rows = list(
                    (
                        await s_check.scalars(
                            select(IngestionRun).where(IngestionRun.status == "running")
                        )
                    ).all()
                )
                assert running_rows == []
    finally:
        app.dependency_overrides.clear()
        get_settings.cache_clear()
        await engine.dispose()
