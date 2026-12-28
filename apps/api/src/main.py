import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, Literal, cast

import structlog
from fastapi import Depends, FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient
from slowapi.errors import RateLimitExceeded
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.agent.checkpointer import (
    create_memory_checkpointer,
    ensure_windows_selector_event_loop,
    open_postgres_checkpointer,
)
from src.agent.graph import OmniNewsAgentRuntime
from src.agent.observability import configure_langsmith_tracing
from src.api.dependencies import limiter
from src.api.v1 import build_api_v1_router
from src.core.config import Settings, get_settings
from src.core.logging import configure_logging
from src.core.read_cache import get_read_cache
from src.core.retention import READ_CACHE_TTL_SEC
from src.core.telemetry import get_process_rss_mb
from src.db.models import Article, EventCluster, IngestionRun, Source
from src.db.session import get_db_session
from src.ingestion.scheduler import AutoIngestStatus, BackgroundIngestionScheduler
from src.nlp.schemas import NLPServiceHealth
from src.nlp.service import get_nlp_service
from src.vector.qdrant_setup import inspect_qdrant_collection

ensure_windows_selector_event_loop()
logger = structlog.get_logger(__name__)


class QdrantHealthInfo(BaseModel):
    exists: bool
    collection_name: str
    status: str
    vectors: list[str]
    sparse_vectors: list[str]
    payload_indexes: list[str]
    payload_index_types: dict[str, str] = Field(default_factory=dict)
    points_count: int


class LastIngestionInfo(BaseModel):
    run_id: str
    status: str
    articles_inserted: int
    rejected_short_or_invalid: int = 0
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    parse_success_rate: float
    started_at: str


class SystemHealthResponse(BaseModel):
    status: str
    app_env: str
    postgres_connected: bool
    active_sources: int
    total_articles: int
    total_clusters: int = 0
    articles_by_lang: dict[str, int]
    qdrant: QdrantHealthInfo
    nlp: NLPServiceHealth
    last_ingestion: LastIngestionInfo | None = None
    auto_ingest: AutoIngestStatus | None = None
    process_rss_mb: float = 0.0
    llm_providers: list[str] = Field(default_factory=list)
    checkpointer_backend: Literal["postgres", "memory"] = "memory"
    langsmith_enabled: bool = False
    uptime_seconds: float = 0.0


def _configured_provider_names(settings: Settings) -> list[str]:
    names: list[str] = []
    if settings.gemini_api_key.strip():
        names.append("gemini")
    if settings.groq_api_key.strip():
        names.append("groq")
    if settings.openrouter_api_key.strip():
        names.append("openrouter")
    if settings.ollama_base_url.strip():
        names.append("ollama")
    if settings.gemini_api_key.strip():
        primary = {settings.gemini_fast_model.strip(), settings.gemini_synth_model.strip()}
        for mdl in settings.gemini_backup_models:
            clean = mdl.strip()
            if clean and clean not in primary:
                names.append(f"gemini:{clean}")
    return names


async def _rate_limit_exceeded_handler(request: Request, exc: Exception) -> JSONResponse:
    del request
    detail = getattr(exc, "detail", "Rate limit exceeded")
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={
            "error": "rate_limit_exceeded",
            "detail": f"Vượt giới hạn tần suất truy cập: {detail}",
        },
    )


@asynccontextmanager
async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
    ensure_windows_selector_event_loop()
    settings = get_settings()
    configure_logging(settings.log_level)
    app_instance.state.langsmith_enabled = configure_langsmith_tracing(settings)

    app_instance.state.started_at_mono = time.monotonic()
    app_instance.state.ingest_lock = asyncio.Lock()

    if settings.nlp_preload_on_startup:
        await get_nlp_service().warmup_async(include_reranker=True)

    async with AsyncExitStack() as stack:
        checkpointer: Any
        backend: Literal["postgres", "memory"] = "memory"
        if settings.app_env != "test" and settings.database_url.startswith("postgresql"):
            try:
                checkpointer = await stack.enter_async_context(open_postgres_checkpointer(settings))
                backend = "postgres"
            except Exception as exc:
                logger.warning(
                    "lifespan_postgres_checkpointer_fallback_memory",
                    error=f"{type(exc).__name__}: {exc}",
                )
                checkpointer = create_memory_checkpointer()
                backend = "memory"
        else:
            checkpointer = create_memory_checkpointer()

        runtime = OmniNewsAgentRuntime(settings=settings, checkpointer=checkpointer)
        app_instance.state.agent_runtime = runtime
        app_instance.state.trend_analytics_service = runtime.analytics_service
        app_instance.state.checkpointer_backend = backend

        scheduler = BackgroundIngestionScheduler(
            settings=settings,
            ingest_lock=app_instance.state.ingest_lock,
        )
        app_instance.state.ingestion_scheduler = scheduler
        scheduler.start()

        try:
            yield
        finally:
            await scheduler.stop()
            await runtime.aclose()


initial_settings = get_settings()
app = FastAPI(
    title="OmniNews AI API",
    version="0.1.0",
    description="Cross-Lingual Real-time News Intelligence & Corrective Multi-Agent RAG",
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(
    CORSMiddleware,
    allow_origins=initial_settings.cors_allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Ingest-Secret"],
)
app.include_router(build_api_v1_router(include_eval=initial_settings.should_expose_eval_endpoints))


@app.get("/api/v1/system/health", response_model=SystemHealthResponse, tags=["System"])
async def system_health(
    request: Request,
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> SystemHealthResponse:
    """Return PostgreSQL, Qdrant hybrid collection, NLP, runtime, and ingestion telemetry."""
    settings = get_settings()
    use_cache = settings.app_env != "test"
    if use_cache:
        cached_health = get_read_cache().get("system_health:v1")
        if isinstance(cached_health, SystemHealthResponse):
            return cached_health
    postgres_connected = False
    active_sources = 0
    total_clusters = 0
    articles_by_lang: dict[str, int] = {"vi": 0, "en": 0}
    last_ingestion: LastIngestionInfo | None = None

    try:
        active_sources = int(
            (await session.scalar(select(func.count(Source.id)).where(Source.is_active.is_(True))))
            or 0
        )
        total_clusters = int((await session.scalar(select(func.count(EventCluster.id)))) or 0)
        lang_rows = (
            await session.execute(
                select(Article.lang, func.count(Article.id)).group_by(Article.lang)
            )
        ).all()
        for lang_code, count_val in lang_rows:
            articles_by_lang[str(lang_code)] = int(count_val)

        latest_run = await session.scalar(
            select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(1)
        )
        if latest_run is not None:
            if latest_run.candidates_fetched > 0:
                succeeded = max(
                    0,
                    latest_run.candidates_fetched
                    - latest_run.extraction_failures
                    - latest_run.rejected_short_or_invalid,
                )
                rate = round(succeeded / latest_run.candidates_fetched, 4)
            else:
                rate = 1.0 if latest_run.duplicates_skipped > 0 else 0.0
            raw_reasons = (
                latest_run.error_details.get("_rejection_reasons")
                if isinstance(latest_run.error_details, dict)
                else None
            )
            clean_reasons: dict[str, int] = (
                {str(k): int(v) for k, v in raw_reasons.items() if isinstance(v, int)}
                if isinstance(raw_reasons, dict)
                else {}
            )
            last_ingestion = LastIngestionInfo(
                run_id=str(latest_run.id),
                status=latest_run.status,
                articles_inserted=latest_run.articles_inserted,
                rejected_short_or_invalid=latest_run.rejected_short_or_invalid,
                rejection_reasons=clean_reasons,
                parse_success_rate=rate,
                started_at=latest_run.started_at.isoformat(),
            )
        postgres_connected = True
    except Exception:
        postgres_connected = False

    qdrant_client = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=5,
        check_compatibility=False,
    )
    try:
        qinfo_raw: dict[str, Any] = await inspect_qdrant_collection(
            qdrant_client, settings.qdrant_collection
        )
    except Exception:
        qinfo_raw = {
            "exists": False,
            "collection_name": settings.qdrant_collection,
            "status": "unreachable",
            "vectors": [],
            "sparse_vectors": [],
            "payload_indexes": [],
            "points_count": 0,
        }
    finally:
        await qdrant_client.close()

    qdrant_info = QdrantHealthInfo(**qinfo_raw)
    nlp_health = get_nlp_service().health_snapshot()
    overall_status = "ok" if (postgres_connected and qdrant_info.exists) else "degraded"

    runtime = getattr(request.app.state, "agent_runtime", None)
    llm_providers = (
        runtime.llm_router.provider_names
        if isinstance(runtime, OmniNewsAgentRuntime)
        else _configured_provider_names(settings)
    )
    raw_backend = getattr(request.app.state, "checkpointer_backend", "memory")
    checkpointer_backend: Literal["postgres", "memory"] = (
        cast(Literal["postgres", "memory"], raw_backend)
        if raw_backend in ("postgres", "memory")
        else "memory"
    )
    started_mono = getattr(request.app.state, "started_at_mono", None)
    uptime_sec = (
        round(max(0.0, time.monotonic() - float(started_mono)), 2)
        if started_mono is not None
        else 0.0
    )

    scheduler = getattr(request.app.state, "ingestion_scheduler", None)
    ingest_lock_obj = getattr(request.app.state, "ingest_lock", None)
    auto_ingest_status = (
        scheduler.snapshot()
        if isinstance(scheduler, BackgroundIngestionScheduler)
        else AutoIngestStatus(
            enabled=settings.should_run_auto_ingest,
            running=bool(ingest_lock_obj and ingest_lock_obj.locked()),
            interval_minutes=settings.auto_ingest_interval_minutes,
        )
    )

    health_resp = SystemHealthResponse(
        status=overall_status,
        app_env=settings.app_env,
        postgres_connected=postgres_connected,
        active_sources=active_sources,
        total_articles=sum(articles_by_lang.values()),
        total_clusters=total_clusters,
        articles_by_lang=articles_by_lang,
        qdrant=qdrant_info,
        nlp=nlp_health,
        last_ingestion=last_ingestion,
        auto_ingest=auto_ingest_status,
        process_rss_mb=get_process_rss_mb(),
        llm_providers=llm_providers,
        checkpointer_backend=checkpointer_backend,
        langsmith_enabled=bool(
            getattr(
                request.app.state,
                "langsmith_enabled",
                bool(settings.langsmith_api_key.strip()),
            )
        ),
        uptime_seconds=uptime_sec,
    )
    if use_cache and overall_status == "ok":
        get_read_cache().set("system_health:v1", health_resp, ttl_sec=READ_CACHE_TTL_SEC)
    return health_resp
