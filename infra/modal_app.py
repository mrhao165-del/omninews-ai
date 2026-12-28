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
    if report is None:
        return {"status": "skipped_or_failed"}
    return {
        "status": report.status,
        "run_id": report.run_id,
        "articles_inserted": report.articles_inserted,
        "duplicates_skipped": report.duplicates_skipped,
    }
