"""Red-Teaming Security Suite: SQL Injection, SSRF, Auth Timing & Rate-Limit Spoofing."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from httpx import ASGITransport
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.agent.web_fallback import (
    WebFallbackService,
    is_safe_public_http_url,
    is_safe_resolved_public_url,
)
from src.api.dependencies import limiter, resolve_rate_limit_client_ip
from src.core.config import Settings, get_settings
from src.db.base import Base
from src.db.models import Article, EventCluster, Source
from src.main import app as live_app
from src.nlp.canonicalizer import EntityCanonicalizer
from src.retrieval.schemas import TrendQueryInput
from src.retrieval.sql_analytics import TrendAnalyticsService


@pytest.mark.security
@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://127.0.0.1/admin",
        "http://127.0.0.1:8000/api/v1/admin/ingest",
        "http://localhost:5432/",
        "http://[::1]:6333/collections",
        "http://[::ffff:127.0.0.1]/secret",
        "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
        "http://10.0.0.5/internal",
        "http://172.16.0.1/metrics",
        "http://192.168.1.1/router",
        "http://0.0.0.0:8000/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://127.0.0.1.nip.io/rebind",
        "http://169.254.169.254.sslip.io/meta",
        "http://localtest.me/admin",
        "http://user:pass@example.com/news",
        "file:///etc/passwd",
        "gopher://127.0.0.1:6379/_INFO",
        "javascript:alert(1)",
        "ftp://example.com/file.txt",
        "http://intranet/only-single-label",
    ],
)
def test_ssrf_blocks_all_private_metadata_rebinding_and_non_http_urls(blocked_url: str) -> None:
    assert is_safe_public_http_url(blocked_url) is False


@pytest.mark.security
@pytest.mark.asyncio
async def test_ssrf_blocks_dns_rebinding_and_redirect_to_loopback_and_binary_oversized() -> None:
    # 1. Public-looking domain whose DNS resolves to AWS metadata IP -> MUST be blocked
    with patch("asyncio.AbstractEventLoop.getaddrinfo", new_callable=AsyncMock) as mock_dns:
        mock_dns.return_value = [(2, 1, 6, "", ("169.254.169.254", 80))]
        assert await is_safe_resolved_public_url("https://rebind-attack.example/news") is False

    # 2. Public URL redirecting (302) to internal loopback admin endpoint -> MUST be blocked
    async def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "redirect.example":
            return httpx.Response(
                302,
                headers={"location": "http://127.0.0.1:8000/api/v1/admin/ingest"},
            )
        if request.url.host == "binary.example":
            return httpx.Response(
                200,
                headers={"content-type": "application/pdf"},
                content=b"%PDF-1.7 binary payload" * 100,
            )
        if request.url.host == "huge.example":
            # 1 MB HTML payload exceeds 512 KB cap; service must cap streaming cleanly
            body = (
                "<html><body><article><p>"
                + ("Tin tức thị trường. " * 40000)
                + "</p></article></body></html>"
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                content=body.encode("utf-8"),
            )
        raise AssertionError(f"SSRF leaked request to forbidden host: {request.url}")

    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        svc = WebFallbackService(settings=Settings(app_env="test"), http_client=client)
        from src.agent.web_fallback import _RawWebHit

        # 302 -> 127.0.0.1 must return None without ever requesting 127.0.0.1
        res_redir = await svc._fetch_and_sanitize_hit(
            client,
            _RawWebHit(
                url="https://redirect.example/start",
                title="Redirect Test",
                snippet="Snippet text long enough for fallback check here.",
                domain="redirect.example",
            ),
        )
        assert res_redir is None

        # Binary PDF MIME must not crash Trafilatura; falls back cleanly to clean snippet
        res_bin = await svc._fetch_and_sanitize_hit(
            client,
            _RawWebHit(
                url="https://binary.example/report.pdf",
                title="Quarterly Report PDF",
                snippet="Clean fallback summary text describing earnings performance.",
                domain="binary.example",
            ),
        )
        assert res_bin is not None
        assert "%PDF" not in res_bin[2]

        # Oversized 1MB page capped at 512 KB without blowing memory
        res_huge = await svc._fetch_and_sanitize_hit(
            client,
            _RawWebHit(
                url="https://huge.example/giant",
                title="Giant News Page",
                snippet="Fallback snippet for giant article page.",
                domain="huge.example",
            ),
        )
        assert res_huge is not None
        assert len(res_huge[2]) <= 900


@pytest.mark.security
@pytest.mark.asyncio
async def test_sql_injection_and_like_wildcard_fuzzing_on_analytics_and_events() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sf = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    now = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)
    cl_id = uuid4()
    async with sf() as session:
        src = Source(
            slug="vnexpress-sec",
            name="VnExpress",
            lang="vi",
            feed_url="https://vnexpress.net/rss/so-hoa.rss",
            default_topic="tech_ai",
            is_active=True,
        )
        session.add(src)
        await session.flush()
        session.add(
            EventCluster(
                id=cl_id,
                canonical_title_vi="NVIDIA mở rộng trung tâm AI tại Việt Nam",
                primary_topic="tech_ai",
                first_seen_at=now,
                last_updated_at=now,
                vi_article_count=1,
                en_article_count=0,
                sentiment_pos_count=1,
                sentiment_neu_count=0,
                sentiment_neg_count=0,
                centroid_embedding=b"\x00" * 16,
            )
        )
        session.add(
            Article(
                id=uuid4(),
                source_id=src.id,
                cluster_id=cl_id,
                canonical_url="https://vnexpress.net/nvidia-ai-vn.html",
                title="NVIDIA mở rộng trung tâm AI tại Việt Nam",
                clean_content="Nội dung bài viết hợp lệ dài hơn 300 ký tự " * 15,
                lang="vi",
                topic="tech_ai",
                published_at=now,
                content_hash="a" * 64,
                sentiment_label="positive",
                sentiment_score=0.9,
            )
        )
        await session.commit()

        svc = TrendAnalyticsService(
            settings=Settings(app_env="test"),
            canonicalizer=EntityCanonicalizer(),
        )
        sqli_payloads = [
            "'; DROP TABLE articles; --",
            "' OR '1'='1",
            "NVIDIA' UNION SELECT password FROM pg_shadow --",
            "%_\\",
        ]
        for payload in sqli_payloads:
            report = await svc.analyze_trends(
                session,
                TrendQueryInput(days_back=7, entity_names=[payload]),
                reference_time=now,
            )
            assert report.total_articles == 0

        # Table must still be intact after all SQLi payloads!
        intact = await svc.analyze_trends(
            session,
            TrendQueryInput(days_back=7),
            reference_time=now,
        )
        assert intact.total_articles == 1

    await engine.dispose()


@pytest.mark.security
@pytest.mark.asyncio
async def test_admin_secret_fail_closed_in_production_and_xff_spoof_blocked() -> None:
    # 1. Placeholder secret MUST fail closed when app_env != "development"
    prod_settings = Settings(app_env="production", ingest_secret="dev-local-ingest-secret")
    assert prod_settings.effective_ingest_secret == ""

    valid_prod = Settings(app_env="production", ingest_secret="super-strong-random-32-byte-secret")
    assert valid_prod.effective_ingest_secret == "super-strong-random-32-byte-secret"

    # 2. Untrusted public peer attempting X-Forwarded-For spoofing MUST be ignored
    scope_public = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/chat/stream",
        "headers": [(b"x-forwarded-for", b"1.2.3.4"), (b"x-real-ip", b"5.6.7.8")],
        "client": ("198.51.100.42", 54321),
    }
    from starlette.requests import Request

    req_public = Request(scope_public)
    with patch(
        "src.api.dependencies.get_settings",
        return_value=Settings(app_env="production", api_trust_proxy_headers=True),
    ):
        assert resolve_rate_limit_client_ip(req_public) == "198.51.100.42"

    # 3. Trusted private proxy forwards real client IP via rightmost valid XFF entry
    scope_proxy = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/chat/stream",
        "headers": [(b"x-forwarded-for", b"spoofed-garbage, 203.0.113.9")],
        "client": ("10.0.0.12", 443),
    }
    req_proxy = Request(scope_proxy)
    with patch(
        "src.api.dependencies.get_settings",
        return_value=Settings(app_env="production", api_trust_proxy_headers=True),
    ):
        assert resolve_rate_limit_client_ip(req_proxy) == "203.0.113.9"

    # 4. Missing or invalid X-Ingest-Secret against /api/v1/admin/ingest returns 401/503
    get_settings.cache_clear()
    limiter.reset()
    with patch(
        "src.api.v1.admin.get_settings",
        return_value=Settings(app_env="production", ingest_secret="prod-secret-xyz"),
    ):
        transport = ASGITransport(app=live_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_missing = await client.post("/api/v1/admin/ingest", json={})
            assert r_missing.status_code == 401
            r_wrong = await client.post(
                "/api/v1/admin/ingest",
                json={},
                headers={"X-Ingest-Secret": "wrong-secret"},
            )
            assert r_wrong.status_code == 401

    # Verify unused FastAPI import isn't needed -> check live_app type
    assert isinstance(live_app, FastAPI)
