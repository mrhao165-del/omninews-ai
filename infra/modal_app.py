"""Modal.com serverless ASGI deployment for OmniNews AI FastAPI + ONNX INT8 backend."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import modal

app = modal.App("omninews-ai-api")

hf_cache_volume = modal.Volume.from_name("omninews-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgomp1", "curl", "ca-certificates")
    .uv_sync(
        uv_project_dir="apps/api",
        groups=[],
        frozen=True,
        extra_options="--no-dev --no-install-project",
    )
    .env(
        {
            "PYTHONPATH": "/app",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "APP_ENV": "production",
            "API_ENABLE_EVAL_ENDPOINTS": "false",
            "HF_HOME": "/app/.cache/huggingface",
            "HF_HUB_DISABLE_XET": "1",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "NLP_PRELOAD_ON_STARTUP": "false",
        }
    )
    .add_local_dir("apps/api/src", remote_path="/app/src")
)


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("omninews-secrets")],
    volumes={"/app/.cache/huggingface": hf_cache_volume},
    memory=8192,
    cpu=2.0,
    scaledown_window=300,
    timeout=600,
)
@modal.concurrent(max_inputs=10)
@modal.asgi_app()
def fastapi_app():  # type: ignore[no-untyped-def]
    """Serve OmniNews AI FastAPI application with LangGraph lifespan."""
    os.chdir("/app")
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")
    from src.main import app as omninews_fastapi_app

    return omninews_fastapi_app


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("omninews-secrets")],
    volumes={"/app/.cache/huggingface": hf_cache_volume},
    schedule=modal.Period(minutes=30),
    memory=8192,
    cpu=2.0,
    timeout=420,
)
async def run_scheduled_auto_ingest() -> dict[str, object]:
    """Independent serverless ingestion cron decoupled from ASGI scaledown_window."""
    os.chdir("/app")
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")
    import asyncio

    from src.core.config import get_settings
    from src.ingestion.scheduler import BackgroundIngestionScheduler

    settings = get_settings()
    if not settings.modal_cron_ingest_enabled:
        return {"status": "disabled", "reason": "MODAL_CRON_INGEST_ENABLED is false"}

    scheduler = BackgroundIngestionScheduler(
        settings=settings,
        ingest_lock=asyncio.Lock(),
    )
    report = await scheduler.run_once(
        respect_schedule=True,
        max_per_source=min(settings.auto_ingest_max_per_source, 4),
        max_new_articles=min(settings.auto_ingest_max_new_articles, 8),
    )

    # Catch up any uncached/pending_review v4-onnx decisions inside the 8 GiB ingest container
    # so the 1 GiB hourly retention cron never loads transformer weights (allow_onnx=False).
    catchup_evaluated = 0
    if settings.news_importance_scoring_enabled:
        from src.retention.onnx_v4 import is_v4_onnx_policy

        if is_v4_onnx_policy(settings.news_retention_policy_version):
            from src.db.session import get_session_factory
            from src.retention.archive import score_articles

            try:
                res = await asyncio.wait_for(
                    score_articles(
                        get_session_factory(),
                        settings,
                        backfill=False,
                        allow_onnx=True,
                    ),
                    timeout=120,
                )
                catchup_evaluated = int(res.get("evaluated", 0))
            except Exception:
                catchup_evaluated = -1
            try:
                hf_cache_volume.commit()
            except Exception as exc:
                print(f"hf_cache_volume commit deferred: {type(exc).__name__}")

    if report is None:
        return {
            "status": "skipped_or_failed",
            "v4_onnx_catchup_evaluated": catchup_evaluated,
        }
    return {
        "status": report.status,
        "run_id": report.run_id,
        "articles_inserted": report.articles_inserted,
        "duplicates_skipped": report.duplicates_skipped,
        "v4_onnx_catchup_evaluated": catchup_evaluated,
    }


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("omninews-secrets")],
    schedule=modal.Cron("15 * * * *"),
    memory=1024,
    cpu=1.0,
    timeout=300,
)
async def run_hourly_news_retention() -> dict[str, object]:
    """Hourly 7-day rolling retention worker (scale-to-zero, zero ONNX loaded, 240s budget)."""
    os.chdir("/app")
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")
    from src.core.config import get_settings
    from src.db.session import get_session_factory
    from src.retention.service import NewsRetentionService

    settings = get_settings()
    service = NewsRetentionService(settings=settings)
    factory = get_session_factory()
    from src.retention.audit import run_scoring
    from src.retention.policy import deletion_allowed
    from src.retention.shadow import run_shadow_observation_tick

    # Independent shadow-mode hard stop (Spec 10 Section 6.1): NEVER call apply() or delete!
    if settings.news_retention_shadow_mode:
        shadow_log = (
            Path(settings.news_retention_shadow_log_path)
            if settings.news_retention_shadow_log_path.strip()
            else None
        )
        return await run_shadow_observation_tick(
            factory,
            settings,
            git_sha=os.environ.get("APP_RELEASE_SHA", ""),
            read_only=False,
            log_path=shadow_log,
            persist_to_db=True,
        )

    scoring = {}
    if settings.news_importance_scoring_enabled:
        import asyncio

        scoring = await asyncio.wait_for(run_scoring(factory, settings), timeout=180)
    if not deletion_allowed(settings):
        async with factory() as session:
            dry = await service.dry_run(session)
        return {
            "mode": "dry_run_guard",
            "scoring": scoring,
            "delete_enabled": False,
            "qdrant_verified": dry.qdrant_verified,
            "expired_articles": dry.expired_articles,
            "clusters_to_delete": dry.clusters_to_delete,
            "clusters_to_update": dry.clusters_to_update,
            "pending_outbox_rows": dry.pending_outbox_rows,
            "expired_qdrant_points": dry.expired_qdrant_points,
        }

    report = await service.apply(factory, max_runtime_sec=60.0)
    return report.model_dump()
