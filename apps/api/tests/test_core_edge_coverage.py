"""Targeted unit tests closing uncovered branches in core Backend modules (Step P5.2 >= 90%)."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from ddgs.exceptions import DDGSException
from fastapi import FastAPI
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from starlette.requests import Request

from src.agent.checkpointer import open_postgres_checkpointer, sqlalchemy_url_to_psycopg_dsn
from src.agent.llm_router import (
    _coerce_structured_output,
    _extract_chunk_text,
    _is_fast_failover_error,
    _is_transient_overload_error,
)
from src.agent.web_fallback import (
    WebFallbackService,
    _ddgs_search_sync,
    _RawWebHit,
    is_safe_resolved_public_url,
)
from src.api.dependencies import (
    _is_trusted_proxy_peer,
    get_agent_runtime,
    get_ingest_lock,
    get_trend_analytics_service,
    resolve_rate_limit_client_ip,
)
from src.core.config import Settings
from src.core.telemetry import get_process_rss_mb
from src.db.base import Base
from src.db.models import Source
from src.ingestion.extractors import discover_source_candidates, fetch_and_clean_candidate
from src.ingestion.pipeline import AsyncIngestionPipeline, _interleave_by_source
from src.ingestion.schemas import RawFeedCandidate


def test_telemetry_rss_windows_and_linux_proc_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    rss = get_process_rss_mb()
    assert rss > 0.0

    # Simulate Linux /proc/self/status branch
    monkeypatch.setattr("src.core.telemetry.sys.platform", "linux")
    fake_status = "Name:\tpython\nVmRSS:\t  102400 kB\n"
    with (
        patch.object(Path, "exists", return_value=True),
        patch.object(Path, "read_text", return_value=fake_status),
    ):
        assert get_process_rss_mb() == 100.0

    with patch.object(Path, "exists", return_value=False):
        assert get_process_rss_mb() == 0.0


@pytest.mark.asyncio
async def test_checkpointer_dsn_conversion_and_postgres_pool_lifecycle() -> None:
    dsn = sqlalchemy_url_to_psycopg_dsn(
        "postgresql+asyncpg://u:p@db.local:5432/omninews?sslmode=require&statement_cache_size=0"
    )
    assert dsn == "postgresql://u:p@db.local:5432/omninews?sslmode=require"

    fake_pool = MagicMock()
    fake_pool.open = AsyncMock()
    fake_pool.close = AsyncMock()
    fake_saver = MagicMock()
    fake_saver.setup = AsyncMock()

    with (
        patch("src.agent.checkpointer.AsyncConnectionPool", return_value=fake_pool),
        patch("src.agent.checkpointer.AsyncPostgresSaver", return_value=fake_saver),
    ):
        async with open_postgres_checkpointer(
            Settings(app_env="test", database_url="postgresql+asyncpg://u:p@127.0.0.1:5432/test")
        ) as saver:
            assert saver is fake_saver

    fake_pool.open.assert_awaited_once()
    fake_saver.setup.assert_awaited_once()
    fake_pool.close.assert_awaited_once()


def test_dependencies_proxy_ip_resolution_and_lazy_state_getters() -> None:
    assert _is_trusted_proxy_peer("127.0.0.1") is True
    assert _is_trusted_proxy_peer("10.1.2.3") is True
    assert _is_trusted_proxy_peer("not-an-ip") is False
    assert _is_trusted_proxy_peer("8.8.8.8") is False

    # X-Real-IP fallback when X-Forwarded-For has only garbage
    req_xreal = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/api/v1/chat/stream",
            "headers": [(b"x-forwarded-for", b"bad-ip"), (b"x-real-ip", b"203.0.113.77")],
            "client": ("127.0.0.1", 12345),
        }
    )
    with patch(
        "src.api.dependencies.get_settings",
        return_value=Settings(app_env="production", api_trust_proxy_headers=True),
    ):
        assert resolve_rate_limit_client_ip(req_xreal) == "203.0.113.77"

    # Lazy fallback initialization on fresh FastAPI app without lifespan
    fresh_app = FastAPI()
    req_fresh = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/health",
            "headers": [],
            "app": fresh_app,
        }
    )
    rt = get_agent_runtime(req_fresh)
    assert get_agent_runtime(req_fresh) is rt
    analytics = get_trend_analytics_service(req_fresh)
    assert get_trend_analytics_service(req_fresh) is analytics
    lock = get_ingest_lock(req_fresh)
    assert get_ingest_lock(req_fresh) is lock


@pytest.mark.asyncio
async def test_web_fallback_tavily_ddg_and_dns_error_branches() -> None:
    # DNS OSError and empty result branches
    with patch(
        "asyncio.AbstractEventLoop.getaddrinfo",
        new_callable=AsyncMock,
        side_effect=OSError("network down"),
    ):
        assert await is_safe_resolved_public_url("https://news.example/a") is False

    with patch("asyncio.AbstractEventLoop.getaddrinfo", new_callable=AsyncMock, return_value=[]):
        assert await is_safe_resolved_public_url("https://news.example/b") is False

    # Tavily API success + fallback to DDG when Tavily raises
    def _mock_handler(request: httpx.Request) -> httpx.Response:
        if "api.tavily.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "url": "https://reuters.com/tech/ai-chip-update",
                            "title": "Reuters AI Chip Update",
                            "content": (
                                "NVIDIA expands AI datacenter supply across Asia and Europe."
                            ),
                        },
                        {
                            "url": "http://127.0.0.1/internal",
                            "title": "Blocked SSRF",
                            "content": "Should be filtered out.",
                        },
                    ]
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler)) as client:
        svc = WebFallbackService(
            settings=Settings(app_env="test", tavily_api_key="tvly-fake-key"),
            http_client=client,
        )
        hits = await svc._search_tavily(client, "NVIDIA AI", max_results=3)
        assert len(hits) == 1
        assert hits[0].domain == "reuters.com"

    # Empty query returns [] immediately
    svc_empty = WebFallbackService(settings=Settings(app_env="test"))
    assert await svc_empty.search_and_rerank(user_question="", query_vi="", query_en="") == []

    # _ddgs_search_sync handles "no results found" cleanly
    fake_ddgs_ctx = MagicMock()
    fake_ddgs_ctx.__enter__.return_value.text.side_effect = DDGSException("No results found.")
    with patch("src.agent.web_fallback.DDGS", return_value=fake_ddgs_ctx):
        assert _ddgs_search_sync("obscure query xyz", 3) == []

    # Paywall stub rejection in _fetch_and_sanitize_hit
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text="<html></html>"))
    ) as client2:
        svc2 = WebFallbackService(settings=Settings(app_env="test"), http_client=client2)
        res = await svc2._fetch_and_sanitize_hit(
            client2,
            _RawWebHit(
                url="https://paywall.example/story",
                title="Paywalled Story",
                snippet="Subscribe to continue reading this article right now.",
                domain="paywall.example",
            ),
        )
        assert res is None


@pytest.mark.asyncio
async def test_extractors_hackernews_arxiv_and_retry_429_branches() -> None:
    hn_source = Source(
        id=1,
        slug="hackernews",
        name="Hacker News",
        lang="en",
        feed_url="https://hacker-news.firebaseio.com/v0/topstories.json",
        feed_type="hackernews_api",
        default_topic="tech_ai",
        is_active=True,
    )
    arxiv_source = Source(
        id=2,
        slug="arxiv",
        name="ArXiv CS.AI",
        lang="en",
        feed_url="https://export.arxiv.org/api/query",
        feed_type="arxiv_atom",
        default_topic="tech_ai",
        is_active=True,
    )

    attempts = {"article": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("topstories.json"):
            return httpx.Response(200, json=[101, 102, 103])
        if url.endswith("/101.json"):
            return httpx.Response(
                200,
                json={
                    "type": "story",
                    "score": 250,
                    "title": "New KV-Cache Compression Paper",
                    "url": "https://blog.example.com/kv-cache-compression",
                    "by": "researcher",
                    "time": 1764244800,
                },
            )
        if url.endswith("/102.json"):
            return httpx.Response(
                200, json={"type": "story", "score": 10, "url": "https://x.com/a"}
            )
        if url.endswith("/103.json"):
            return httpx.Response(404)
        if "export.arxiv.org" in url:
            atom = (
                '<?xml version="1.0" encoding="utf-8"?>'
                '<feed xmlns="http://www.w3.org/2005/Atom">'
                "<entry><id>https://arxiv.org/abs/2611.12345</id>"
                "<title>Efficient Cross-Lingual Retrieval</title>"
                "<summary>" + ("Detailed abstract text for arxiv paper. " * 12) + "</summary>"
                "<updated>2026-11-27T10:00:00Z</updated></entry></feed>"
            )
            return httpx.Response(200, text=atom)
        if "retry-429.example" in url:
            attempts["article"] += 1
            if attempts["article"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0"})
            html_doc = (
                "<html><head><title>Retry OK</title></head><body><article><p>"
                + ("Thị trường tài chính toàn cầu ghi nhận tăng trưởng tích cực. " * 12)
                + "</p></article></body></html>"
            )
            return httpx.Response(200, text=html_doc)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        hn_cands = await discover_source_candidates(hn_source, client, max_items=5)
        assert len(hn_cands) == 1
        assert hn_cands[0].canonical_url == "https://blog.example.com/kv-cache-compression"

        arxiv_cands = await discover_source_candidates(arxiv_source, client, max_items=5)
        assert len(arxiv_cands) == 1
        assert arxiv_cands[0].prebuilt_content is not None

        payload, status = await fetch_and_clean_candidate(
            arxiv_cands[0], client, min_content_chars=100
        )
        assert status == "ok" and payload is not None

        retry_cand = RawFeedCandidate(
            source_id=1,
            source_slug="test",
            source_lang="vi",
            default_topic="finance_macro",
            raw_url="https://retry-429.example/news/1",
            canonical_url="https://retry-429.example/news/1",
            title_hint="Retry OK",
        )
        payload2, status2 = await fetch_and_clean_candidate(
            retry_cand, client, min_content_chars=100
        )
        assert status2 == "ok" and payload2 is not None
        assert attempts["article"] == 2


@pytest.mark.asyncio
async def test_pipeline_interleave_and_schedule_skip_branches() -> None:
    cands = [
        RawFeedCandidate(
            source_id=1,
            source_slug="s1",
            source_lang="vi",
            default_topic="tech_ai",
            raw_url="https://a.example/1",
            canonical_url="https://a.example/1",
        ),
        RawFeedCandidate(
            source_id=1,
            source_slug="s1",
            source_lang="vi",
            default_topic="tech_ai",
            raw_url="https://a.example/2",
            canonical_url="https://a.example/2",
        ),
        RawFeedCandidate(
            source_id=2,
            source_slug="s2",
            source_lang="vi",
            default_topic="tech_ai",
            raw_url="https://b.example/1",
            canonical_url="https://b.example/1",
        ),
    ]
    interleaved = _interleave_by_source(cands, limit=2)
    assert {c.source_slug for c in interleaved} == {"s1", "s2"}

    # respect_schedule skips recently polled source cleanly
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sf = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    async with sf() as session:
        session.add(
            Source(
                slug="recent-src",
                name="Recent Source",
                lang="vi",
                feed_url="https://recent.example/rss",
                default_topic="tech_ai",
                is_active=True,
                poll_interval_minutes=60,
                last_fetched_at=datetime.now(UTC) - timedelta(minutes=5),
            )
        )
        await session.commit()

        pipe = AsyncIngestionPipeline(settings=Settings(app_env="test"))
        report = await pipe.run(session, respect_schedule=True, force=False)
        assert report.sources_attempted == 0
        assert report.status == "completed"
    await engine.dispose()


def test_llm_router_error_classifiers_and_json_coercion() -> None:
    class _MiniSchema(BaseModel):
        verdict: str

    assert _is_fast_failover_error(TimeoutError("deadline exceeded")) is True
    assert _is_fast_failover_error(RuntimeError("HTTP 429 quota exceeded")) is True
    assert _is_transient_overload_error(TimeoutError("timed out")) is True
    assert _is_transient_overload_error(RuntimeError("429 rate_limit")) is False
    assert _is_transient_overload_error(RuntimeError("503 service unavailable")) is True
    assert _extract_chunk_text([{"text": "Xin "}, "chào"]) == "Xin chào"
    assert _extract_chunk_text(12345) == ""

    parsed: Any = _coerce_structured_output('```json\n{"verdict": "sufficient"}\n```', _MiniSchema)
    assert parsed.verdict == "sufficient"
    assert _coerce_structured_output({"verdict": "ok"}, _MiniSchema).verdict == "ok"


def test_core_logging_and_configured_provider_names() -> None:
    from src.core.logging import configure_logging
    from src.main import _configured_provider_names

    configure_logging("DEBUG")
    configure_logging("INFO")

    full_settings = Settings(
        app_env="test",
        gemini_api_key="g-key",
        groq_api_key="q-key",
        openrouter_api_key="or-key",
        ollama_base_url="http://127.0.0.1:11434",
        gemini_backup_models=["gemini-3.1-flash-lite-preview"],
    )
    names = _configured_provider_names(full_settings)
    assert names == [
        "gemini",
        "groq",
        "openrouter",
        "ollama",
        "gemini:gemini-3.1-flash-lite-preview",
    ]


@pytest.mark.asyncio
async def test_qdrant_setup_recreate_mismatched_index_and_inspect() -> None:
    from types import SimpleNamespace

    from qdrant_client import AsyncQdrantClient

    from src.vector.qdrant_setup import ensure_qdrant_collection, inspect_qdrant_collection

    mem = AsyncQdrantClient(location=":memory:")
    try:
        missing = await inspect_qdrant_collection(mem, "does_not_exist")
        assert missing["exists"] is False and missing["status"] == "missing"

        created = await ensure_qdrant_collection(mem, "test_coll_p5")
        assert created is True
        info = await inspect_qdrant_collection(mem, "test_coll_p5")
        assert info["exists"] is True
        assert "dense" in info["vectors"]
        assert "sparse" in info["sparse_vectors"]

        # Simulate mismatched payload index type requiring delete + recreate
        mock_client = MagicMock()
        mock_client.collection_exists = AsyncMock(return_value=True)
        mock_client.get_collection = AsyncMock(
            return_value=SimpleNamespace(
                payload_schema={"lang": SimpleNamespace(data_type="integer")}
            )
        )
        mock_client.delete_payload_index = AsyncMock()
        mock_client.create_payload_index = AsyncMock()
        created2 = await ensure_qdrant_collection(mock_client, "test_coll_p5")
        assert created2 is False
        mock_client.delete_payload_index.assert_awaited_once_with(
            collection_name="test_coll_p5",
            field_name="lang",
        )
    finally:
        await mem.close()


@pytest.mark.asyncio
async def test_eval_benchmark_chat_threads_and_lifespan_without_onnx(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage, HumanMessage

    from src.api.v1 import eval_arena
    from src.api.v1.eval_arena import _read_benchmark_report_sync
    from src.main import app, lifespan
    from src.retrieval.schemas import RetrievedSource

    # 1. Missing & invalid benchmark JSON paths
    assert _read_benchmark_report_sync(tmp_path / "missing.json").available is False
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-valid", encoding="utf-8")
    assert _read_benchmark_report_sync(bad_json).available is False

    # 2. Valid benchmark JSON served via GET /api/v1/eval/benchmark
    good_json = tmp_path / "good.json"
    good_json.write_text(
        (
            '{"generated_at_utc":"2026-12-02T05:00:00Z","total_samples":100,'
            '"reference_time_iso":"2026-11-27T18:00:00Z","judge_backend":"gemini",'
            '"embeddings_backend":"gemini-embedding-001","configs":[{'
            '"config_id":"D","label":"Config D","retrieval_mode":"full_hybrid_rerank",'
            '"enable_corrective_loop":true,"samples_evaluated":100,"hit_rate_at_6":0.95,'
            '"mrr_at_10":0.91,"faithfulness":0.94,"answer_relevancy":0.90,'
            '"context_precision":0.92,"refusal_accuracy":0.95,'
            '"vietnamese_compliance_rate":1.0,"valid_citation_rate":1.0,'
            '"composite_score":0.935,"p50_latency_ms":3000,"p95_latency_ms":6000}],'
            '"gate5":{"faithfulness_pass":true,"answer_relevancy_pass":true,'
            '"context_precision_pass":true,"vietnamese_compliance_pass":true,'
            '"valid_citation_pass":true,"ablation_gain_pct":31.5,'
            '"ablation_gain_pass":true,"overall_pass":true}}'
        ),
        encoding="utf-8",
    )

    fake_graph = MagicMock()
    sample_src = RetrievedSource(
        citation_id=1,
        article_id="art-1",
        lang="en",
        source_name="CNBC",
        title="NVIDIA Update",
        url="https://www.cnbc.com/nvidia",
        published_at="2026-11-27T10:00:00Z",
        rerank_score=0.95,
        excerpt="NVIDIA AI chip demand.",
    )
    fake_runtime = MagicMock()
    fake_runtime.graph = fake_graph

    prev_rt = getattr(app.state, "agent_runtime", None)
    app.state.agent_runtime = fake_runtime
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            with patch.object(eval_arena, "_BENCHMARK_JSON_PATH", good_json):
                r_bench = await client.get("/api/v1/eval/benchmark")
                assert r_bench.status_code == 200
                body = r_bench.json()
                assert body["available"] is True
                assert body["total_samples"] == 100
                assert body["gate5"]["overall_pass"] is True

            # Thread history: 422 blank, 404 missing, 404 empty-content, 200 populated
            r_blank = await client.get("/api/v1/chat/threads/%20")
            assert r_blank.status_code == 422

            fake_graph.aget_state = AsyncMock(return_value=SimpleNamespace(values={}))
            assert (await client.get("/api/v1/chat/threads/missing-tid")).status_code == 404

            fake_graph.aget_state = AsyncMock(
                return_value=SimpleNamespace(values={"messages": [HumanMessage(content="   ")]})
            )
            assert (await client.get("/api/v1/chat/threads/empty-tid")).status_code == 404

            fake_graph.aget_state = AsyncMock(
                return_value=SimpleNamespace(
                    values={
                        "messages": [
                            HumanMessage(content="Tin mới NVIDIA?"),
                            AIMessage(content="Nhu cầu chip AI tăng mạnh [1]."),
                        ],
                        "retrieved_sources": [sample_src],
                        "verification_passed": True,
                    }
                )
            )
            r_ok = await client.get("/api/v1/chat/threads/good-tid")
            assert r_ok.status_code == 200
            data = r_ok.json()
            assert len(data["messages"]) == 2
            assert data["last_verification_passed"] is True
            assert len(data["last_sources"]) == 1
    finally:
        app.state.agent_runtime = prev_rt

    # 3. Lifespan postgres checkpointer fallback -> memory cleanly without real DB/ONNX
    test_settings = Settings(
        app_env="development",
        database_url="postgresql+asyncpg://u:p@127.0.0.1:59999/omninews",
        nlp_preload_on_startup=False,
    )
    fake_app = FastAPI()
    with (
        patch("src.main.get_settings", return_value=test_settings),
        patch("src.main.open_postgres_checkpointer", side_effect=RuntimeError("pg down")),
    ):
        async with lifespan(fake_app):
            assert fake_app.state.checkpointer_backend == "memory"


@pytest.mark.asyncio
async def test_events_and_analytics_routes_zero_onnx_for_ci() -> None:
    """Exercise /api/v1/events, /api/v1/events/{id}, and /api/v1/analytics/pulse without ONNX."""
    from collections.abc import AsyncIterator
    from uuid import uuid4

    from src.db.models import Article, EventCluster
    from src.db.session import get_db_session
    from src.main import app
    from src.retrieval.sql_analytics import TrendAnalyticsService

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sf = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    cid = uuid4()
    now = datetime.now(UTC)
    async with sf() as session:
        s_vi = Source(
            slug="vne-ci",
            name="VnExpress",
            lang="vi",
            feed_url="https://vnexpress.net/rss",
            default_topic="tech_ai",
        )
        s_en = Source(
            slug="cnbc-ci",
            name="CNBC",
            lang="en",
            feed_url="https://cnbc.com/rss",
            default_topic="tech_ai",
        )
        session.add_all([s_vi, s_en])
        await session.flush()
        session.add(
            EventCluster(
                id=cid,
                canonical_title_vi="SAP tái cơ cấu AI",
                summary_vi="Tóm tắt SAP AI",
                primary_topic="tech_ai",
                first_seen_at=now - timedelta(hours=4),
                last_updated_at=now - timedelta(hours=1),
                vi_article_count=1,
                en_article_count=1,
                sentiment_pos_count=0,
                sentiment_neu_count=1,
                sentiment_neg_count=1,
                centroid_embedding=b"\x00" * 16,
            )
        )
        session.add_all(
            [
                Article(
                    source_id=s_vi.id,
                    cluster_id=cid,
                    canonical_url="https://vnexpress.net/sap-ci",
                    content_hash="1" * 64,
                    lang="vi",
                    title="SAP tái cấu trúc AI",
                    clean_content="Nội dung tiếng Việt về SAP và AI.",
                    published_at=now - timedelta(hours=1),
                    topic="tech_ai",
                    sentiment_label="negative",
                    sentiment_score=0.88,
                ),
                Article(
                    source_id=s_en.id,
                    cluster_id=cid,
                    canonical_url="https://cnbc.com/sap-ci",
                    content_hash="2" * 64,
                    lang="en",
                    title="SAP AI Pivot",
                    clean_content="English content on SAP AI restructuring.",
                    published_at=now - timedelta(hours=2),
                    topic="tech_ai",
                    sentiment_label="neutral",
                    sentiment_score=0.72,
                ),
            ]
        )
        await session.commit()

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with sf() as s:
            yield s

    prev_override = app.dependency_overrides.get(get_db_session)
    prev_analytics = getattr(app.state, "trend_analytics_service", None)
    app.dependency_overrides[get_db_session] = _override_db
    app.state.trend_analytics_service = TrendAnalyticsService()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r_list = await client.get("/api/v1/events?topic=tech_ai&lang_coverage=bilingual&days=7")
            assert r_list.status_code == 200
            assert r_list.json()["total"] == 1

            r_det = await client.get(f"/api/v1/events/{cid}")
            assert r_det.status_code == 200
            assert len(r_det.json()["articles"]) == 2
            assert r_det.json()["comparison"]["earliest_lang"] == "en"

            r_404 = await client.get(f"/api/v1/events/{uuid4()}")
            assert r_404.status_code == 404

            r_pulse = await client.get("/api/v1/analytics/pulse?window=7d&topic=tech_ai")
            assert r_pulse.status_code == 200
            assert r_pulse.json()["total_articles"] == 2
    finally:
        if prev_override is None:
            app.dependency_overrides.pop(get_db_session, None)
        else:
            app.dependency_overrides[get_db_session] = prev_override
        app.state.trend_analytics_service = prev_analytics
        await engine.dispose()
