"""Adversarial & unit verification for the 8-layer Article Quality Gate, Scheduler & CLI Audit."""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import httpx
import pytest
import respx
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.core.config import Settings
from src.core.network_security import safe_fetch_html_document
from src.db.base import Base
from src.db.models import Article, EventCluster, Source
from src.ingestion.cli import cmd_audit_quality
from src.ingestion.extractors import fetch_and_clean_candidate
from src.ingestion.pipeline import AsyncIngestionPipeline
from src.ingestion.quality_gate import (
    QualityGateConfig,
    compute_text_simhash,
    evaluate_article_quality,
    hamming_distance_64,
)
from src.ingestion.sanitizer import detect_strict_article_lang, has_encoding_corruption
from src.ingestion.scheduler import BackgroundIngestionScheduler
from src.ingestion.schemas import RawFeedCandidate
from src.ingestion.url_utils import is_blocked_redirect_target
from src.nlp.enrichment import EnrichmentBatchStats

_VALID_VI_TITLE = "NVIDIA mở rộng trung tâm dữ liệu AI tại Việt Nam và Đông Nam Á"
_VALID_VI_BODY = (
    "Theo báo cáo công bố sáng nay tại Hà Nội, NVIDIA cùng các đối tác công nghệ trong nước "
    "đã ký kết thỏa thuận mở rộng hạ tầng siêu máy tính AI phục vụ nghiên cứu và doanh nghiệp.\n\n"
    "Các chuyên gia bán dẫn đánh giá làn sóng đầu tư trung tâm dữ liệu xanh sẽ giúp kỹ sư "
    "Việt Nam tiếp cận nhanh hơn với hệ sinh thái chip Blackwell và phần mềm tối ưu LLM.\n\n"
    "Đại diện bộ phận phát triển hạ tầng nhấn mạnh nhu cầu đào tạo nhân lực chuyên sâu vẫn là "
    "yếu tố then chốt quyết định năng lực cạnh tranh của khu vực trong giai đoạn 2026–2030."
)

_VALID_EN_TITLE = (
    "Federal Reserve Signals Patient Approach on Interest Rate Cuts Amid Sticky Services Inflation"
)
_VALID_EN_BODY = (
    "Federal Reserve policymakers indicated Tuesday that recent readings on services inflation "
    "warrant a cautious pace of interest rate reductions over the coming quarters.\n\n"
    "Speaking after the latest economic release, officials noted that labor market conditions "
    "remain resilient while Treasury yields reacted moderately across major bond maturities.\n\n"
    "Economists across Wall Street adjusted fourth-quarter rate forecasts following the remarks, "
    "highlighting persistent housing costs and global energy prices as key upside risks."
)


def _strict_cfg() -> QualityGateConfig:
    return QualityGateConfig.from_settings(Settings(app_env="production"), strict=True)


# --- Layer 2-8 Quality Gate Adversarial Scenarios ---


def test_quality_gate_accepts_valid_vi_and_en_articles() -> None:
    now = datetime.now(UTC)
    vi_verdict = evaluate_article_quality(
        title=_VALID_VI_TITLE,
        clean_content=_VALID_VI_BODY,
        published_at=now - timedelta(hours=2),
        summary_hint="Đọc thêm",  # Dirty short RSS hint must fall back cleanly to body prose
        fallback_lang="vi",
        config=_strict_cfg(),
        reference_now=now,
    )
    assert vi_verdict.passed is True
    assert vi_verdict.detected_lang == "vi"
    assert vi_verdict.clean_lead is not None and len(vi_verdict.clean_lead) >= 80
    assert vi_verdict.clean_lead != "Đọc thêm"
    assert vi_verdict.simhash is not None

    en_verdict = evaluate_article_quality(
        title=_VALID_EN_TITLE,
        clean_content=_VALID_EN_BODY,
        published_at=now - timedelta(hours=1),
        summary_hint=(
            "Federal Reserve officials urged patience on rate cuts as inflation stayed firm."
        ),
        fallback_lang="en",
        config=_strict_cfg(),
        reference_now=now,
    )
    assert en_verdict.passed is True
    assert en_verdict.detected_lang == "en"


@pytest.mark.parametrize(
    ("title", "body", "age_days", "expected_reason"),
    [
        # Layer 2: Encoding corruption
        (
            _VALID_VI_TITLE,
            f"Nội dung bị lỗi \ufffd\ufffd nghiêm trọng. {_VALID_VI_BODY}",
            1,
            "encoding_corrupted",
        ),
        (
            _VALID_EN_TITLE,
            f"Corrupted text Ã© Ã¨ â€™ â€œ here. {_VALID_EN_BODY}",
            1,
            "encoding_corrupted",
        ),
        # Layer 3: Cloudflare / Soft-404 / Paywall (title or body)
        (
            "Just a moment... NVIDIA AI chip update for investors",
            _VALID_VI_BODY,
            1,
            "paywall_or_bot_block",
        ),
        (
            "Cập nhật tình hình thị trường công nghệ toàn cầu hôm nay",
            "Trang bạn tìm kiếm không tồn tại hoặc đã bị xóa khỏi hệ thống báo chí. " * 12,
            1,
            "paywall_or_bot_block",
        ),
        (
            "Global semiconductor outlook shifts after export review",
            "Subscribe to continue reading. Already a subscriber? Sign in to continue. " * 10,
            1,
            "paywall_or_bot_block",
        ),
        (
            "Doanh nghiệp công nghệ nội địa công bố chiến lược mới",
            "Vui lòng đăng nhập để đọc tiếp bài viết. Nội dung này dành riêng cho thành viên VIP. "
            * 10,
            1,
            "paywall_or_bot_block",
        ),
        # Layer 3 & 4: Soft-404 title vs Invalid / short / error titles
        ("404 Not Found", _VALID_VI_BODY, 1, "paywall_or_bot_block"),
        ("Untitled", _VALID_VI_BODY, 1, "invalid_title"),
        ("Quá ngắn", _VALID_VI_BODY, 1, "invalid_title"),
        ("123456 7890 !!! ??? ###", _VALID_VI_BODY, 1, "invalid_title"),
        # Layer 5: Too short (< 400 chars or < 65 words)
        (
            _VALID_VI_TITLE,
            "Bản tin vắn NVIDIA mở rộng hợp tác AI tại Việt Nam tuần này.",
            1,
            "too_short",
        ),
        (
            _VALID_VI_TITLE,
            "NVIDIA cùng đối tác tại Hà Nội vừa ký thỏa thuận hợp tác hạ tầng AI và chip bán dẫn.",
            1,
            "too_short",
        ),
        # Layer 5: Low prose quality (< 3 sentences, numeric stock table, repeated lines, link spam)
        (
            _VALID_EN_TITLE,
            (
                "Federal Reserve officials noted inflation data stayed elevated in recent months "
                "across every tracked core sector while investors waited patiently for quarterly "
                "policy updates, liquidity assessments, bank supervision reports, regional survey "
                "benchmarks, consumer spending estimates, payroll revisions, and guidance on "
                "future benchmark interest rate adjustments across sovereign bond markets, "
                "global treasury desks, commercial lenders, central clearing houses, and major "
                "financial institutions across Europe, Asia, and North America this fiscal year"
            ),
            1,
            "low_prose_quality",
        ),
        (
            "Bảng giá chứng khoán và tỷ giá ngoại tệ cập nhật phiên sáng nay",
            "VNM 74.2 +0.5% | FPT 138.4 +1.2% | VCB 92.1 -0.1% | HPG 27.8 +0.9%. " * 12,
            1,
            "low_prose_quality",
        ),
        (
            "Tin tức tổng hợp thị trường doanh nghiệp Việt Nam mới nhất hôm nay",
            "\n".join(["Dòng menu lặp lại về doanh nghiệp thị trường." for _ in range(10)])
            + "\nDòng hai kết thúc.\nDòng ba kết thúc.",
            1,
            "low_prose_quality",
        ),
        (
            "Tổng hợp danh sách liên kết báo chí công nghệ nổi bật tuần qua",
            "Tin tức https://a.test/1 https://a.test/2 https://a.test/3 https://a.test/4 " * 15,
            1,
            "low_prose_quality",
        ),
        # Layer 6: Wrong language (3rd foreign language or unaccented Vietnamese)
        (
            "AI Semiconductor Expansion Across East Asian Markets Continues Rapidly",
            "人工智能芯片基础设施正在迅速扩展到亚洲和欧洲的主要云计算中心。" * 10
            + "\n本文介绍了最新半导体供应链发展和高性能计算架构投资计划。",
            1,
            "wrong_language",
        ),
        (
            "Tin tuc cong nghe Viet Nam va thi truong ban dan toan cau",
            (
                "Cac doanh nghiep cong nghe dang day manh dau tu ha tang may chu tri tue nhan tao "
                "tai Ha Noi va Thanh pho Ho Chi Minh trong nam nay.\n\n"
                "Nhieu chuyen gia nhan dinh xu huong nay se tiep tuc tang truong manh trong "
                "nam toi nho nhu cau tinh toan dam may tang cao va su ho tro tu quoc te.\n\n"
                "Thi truong lao dong ky thuat cao cung dang ghi nhan nhu cau tuyen dung ky su "
                "phan mem va ban dan lon chua tung co trong thap ky qua."
            ),
            1,
            "wrong_language",
        ),
        # Layer 7: Future (>24h) or stale (>14 days) publication date
        (_VALID_VI_TITLE, _VALID_VI_BODY, -5, "invalid_or_stale_date"),
        (_VALID_EN_TITLE, _VALID_EN_BODY, 30, "invalid_or_stale_date"),
        # Layer 8: Title-Body mismatch (scraped wrong sidebar box)
        (
            "Apple ra mắt dòng máy tính MacBook Pro dùng chip M5 siêu tiết kiệm điện",
            (
                "Ngân hàng Trung ương châu Âu vừa công bố biên bản cuộc họp chính sách tiền tệ "
                "với nhiều nhận định thận trọng về triển vọng tăng trưởng kinh tế khu vực.\n\n"
                "Các chuyên gia kinh tế tại Frankfurt đánh giá lạm phát dịch vụ vẫn đang ở mức "
                "cần theo dõi sát sao trước khi có bất kỳ điều chỉnh lãi suất điều hành nào.\n\n"
                "Thị trường trái phiếu chính phủ Đức và Pháp ghi nhận thanh khoản ổn định sau "
                "khi báo cáo việc làm hàng quý và cán cân thương mại được công bố chính thức."
            ),
            1,
            "title_body_mismatch",
        ),
    ],
)
def test_quality_gate_rejects_every_garbage_category(
    title: str,
    body: str,
    age_days: int,
    expected_reason: str,
) -> None:
    now = datetime.now(UTC)
    verdict = evaluate_article_quality(
        title=title,
        clean_content=body,
        published_at=now - timedelta(days=age_days),
        fallback_lang="vi",
        config=_strict_cfg(),
        reference_now=now,
    )
    assert verdict.passed is False
    assert verdict.reason == expected_reason


def test_quality_gate_clamps_small_timezone_future_skew_to_now() -> None:
    now = datetime.now(UTC)
    verdict = evaluate_article_quality(
        title=_VALID_VI_TITLE,
        clean_content=_VALID_VI_BODY,
        published_at=now + timedelta(hours=3),
        fallback_lang="vi",
        config=_strict_cfg(),
        reference_now=now,
    )
    assert verdict.passed is True
    assert verdict.normalized_published_at == now


def test_strict_lang_and_corruption_helpers() -> None:
    assert has_encoding_corruption("Clean text bình thường") is False
    assert has_encoding_corruption("Broken \ufffd\ufffd text") is True
    assert detect_strict_article_lang(_VALID_VI_BODY) == "vi"
    assert detect_strict_article_lang(_VALID_EN_BODY) == "en"
    assert (
        detect_strict_article_lang(
            "Le marché mondial des semi-conducteurs connaît une forte croissance cette année. "
            "Les investissements européens dans l'intelligence artificielle augmentent rapidement."
        )
        == "other"
    )


def test_simhash_near_duplicate_detection() -> None:
    alt_body = _VALID_VI_BODY.replace("sáng nay tại Hà Nội", "hôm nay tại thủ đô Hà Nội").replace(
        "2026–2030", "2026-2030"
    )
    sh1 = compute_text_simhash(_VALID_VI_BODY)
    sh2 = compute_text_simhash(alt_body)
    sh_other = compute_text_simhash(_VALID_EN_BODY)
    assert hamming_distance_64(sh1, sh2) <= 6
    assert hamming_distance_64(sh1, sh_other) > 10


# --- Network Fetch Guards (SSRF, Redirect to login/media, PDF MIME, >2MB cap) ---


@pytest.mark.asyncio
async def test_safe_fetch_blocks_login_redirect_ssrf_binary_and_oversized_pages() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://news.example.com/to-login":
            return httpx.Response(
                302, headers={"location": "https://news.example.com/login?next=1"}
            )
        if url == "https://news.example.com/to-local":
            return httpx.Response(302, headers={"location": "http://127.0.0.1:8000/secret"})
        if url == "https://news.example.com/file.pdf":
            return httpx.Response(
                200,
                headers={"content-type": "application/pdf"},
                content=b"%PDF-1.7 binary bytes",
            )
        if url == "https://news.example.com/huge":
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                content=b"<html><body>" + (b"x" * 200_000) + b"</body></html>",
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        r_login = await safe_fetch_html_document(
            client,
            "https://news.example.com/to-login",
            allow_nxdomain=True,
            blocked_url_predicate=is_blocked_redirect_target,
        )
        assert not r_login.ok and r_login.failure_reason == "unsafe_or_media_redirect"

        r_ssrf = await safe_fetch_html_document(
            client,
            "https://news.example.com/to-local",
            allow_nxdomain=True,
            blocked_url_predicate=is_blocked_redirect_target,
        )
        assert not r_ssrf.ok and r_ssrf.failure_reason == "unsafe_or_media_redirect"

        r_pdf = await safe_fetch_html_document(
            client,
            "https://news.example.com/file.pdf",
            allow_nxdomain=True,
        )
        assert not r_pdf.ok and r_pdf.failure_reason == "invalid_content_type"

        r_huge = await safe_fetch_html_document(
            client,
            "https://news.example.com/huge",
            max_bytes=64_000,
            allow_nxdomain=True,
        )
        assert not r_huge.ok and r_huge.failure_reason == "response_too_large"


@pytest.mark.asyncio
async def test_extractor_strict_returns_exact_rejection_reason() -> None:
    html_paywall = (
        "<html><body><article><p>Subscribe to continue reading. Sign in to continue reading."
        "</p></article></body></html>"
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text=html_paywall,
            )
        )
    ) as client:
        cand = RawFeedCandidate(
            source_id=1,
            source_slug="test_en",
            source_lang="en",
            default_topic="business",
            raw_url="https://news.example.com/story-paywall",
            canonical_url="https://news.example.com/story-paywall",
            title_hint="Semiconductor export update from Europe today",
            published_at_hint=datetime.now(UTC),
        )
        payload, status = await fetch_and_clean_candidate(
            cand,
            client,
            min_content_chars=400,
            settings=Settings(app_env="test"),
            strict=True,
        )
        assert payload is None
        assert status == "paywall_or_bot_block"


# --- Pipeline: Near-Dup Blocking, Atomic Orphan Rollback & Rejection Telemetry ---


@pytest.mark.asyncio
async def test_pipeline_blocks_near_dup_and_prunes_failed_nlp_orphans() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    now = datetime.now(UTC)
    pub_rfc = now.strftime("%a, %d %b %Y %H:%M:%S GMT")
    async with sf() as session:
        src = Source(
            slug="vi_strict",
            name="Báo Việt Chuẩn",
            lang="vi",
            feed_url="https://vistrict.example/rss.xml",
            feed_type="rss_trafilatura",
            default_topic="tech_ai",
            poll_interval_minutes=30,
            is_active=True,
        )
        session.add(src)
        await session.flush()
        # Seed existing article for near-duplicate detection
        session.add(
            Article(
                id=uuid4(),
                source_id=src.id,
                canonical_url="https://vistrict.example/existing-nvidia",
                content_hash="f" * 64,
                lang="vi",
                title=_VALID_VI_TITLE,
                lead_excerpt="Tóm tắt chuẩn sạch.",
                clean_content=_VALID_VI_BODY,
                published_at=now - timedelta(hours=1),
                topic="tech_ai",
                sentiment_label="positive",
                sentiment_score=0.9,
                chunk_count=2,
            )
        )
        await session.commit()

    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>VI</title>
      <item>
        <title>{_VALID_VI_TITLE}</title>
        <link>https://vistrict.example/near-dup-nvidia</link>
        <pubDate>{pub_rfc}</pubDate>
      </item>
      <item>
        <title>{_VALID_EN_TITLE}</title>
        <link>https://vistrict.example/valid-fed-article</link>
        <pubDate>{pub_rfc}</pubDate>
      </item>
      <item>
        <title>Paywall Test Story Across Markets</title>
        <link>https://vistrict.example/locked-subscriber-story</link>
        <pubDate>{pub_rfc}</pubDate>
      </item>
      <item>
        <title>Blocked Paywall Path Discovery Filter</title>
        <link>https://vistrict.example/paywall/member-only</link>
        <pubDate>{pub_rfc}</pubDate>
      </item>
    </channel></rss>"""

    html_near_dup = (
        f"<html><body><article><p>{_VALID_VI_BODY.replace('Hà Nội', 'TP.HCM')}"
        "</p></article></body></html>"
    )
    html_valid_fed = (
        "<html><body><article>"
        + "".join(f"<p>{p}</p>" for p in _VALID_EN_BODY.split("\n\n"))
        + "</article></body></html>"
    )
    html_paywall = (
        "<html><body><article><p>Subscribe to continue reading. "
        "Already a subscriber? Sign in to continue.</p></article></body></html>"
    )

    settings = Settings(
        app_env="test",
        ingest_min_content_chars=400,
        nlp_enrich_on_ingest=True,
        clustering_cluster_on_ingest=False,
    )
    # Mock enricher failure -> must prune orphan so DB has ZERO chunk_count=0 rows!
    mock_nlp = MagicMock()
    pipeline = AsyncIngestionPipeline(settings=settings, nlp_service=mock_nlp)

    with (
        respx.mock(assert_all_called=False) as mock_http,
        patch(
            "src.ingestion.pipeline.ArticleEnrichmentProcessor.enrich_articles_by_ids"
        ) as mock_enrich,
    ):

        async def _fail_enrich(
            _session: AsyncSession, article_ids: list[UUID]
        ) -> EnrichmentBatchStats:
            return EnrichmentBatchStats(
                articles_attempted=len(article_ids),
                articles_enriched=0,
                errors={str(aid): "MockONNXError" for aid in article_ids},
            )

        mock_enrich.side_effect = _fail_enrich
        mock_http.get("https://vistrict.example/rss.xml").mock(
            return_value=httpx.Response(200, text=rss_xml)
        )
        mock_http.get("https://vistrict.example/near-dup-nvidia").mock(
            return_value=httpx.Response(
                200, headers={"content-type": "text/html"}, text=html_near_dup
            )
        )
        mock_http.get("https://vistrict.example/valid-fed-article").mock(
            return_value=httpx.Response(
                200, headers={"content-type": "text/html"}, text=html_valid_fed
            )
        )
        mock_http.get("https://vistrict.example/locked-subscriber-story").mock(
            return_value=httpx.Response(
                200, headers={"content-type": "text/html"}, text=html_paywall
            )
        )

        async with httpx.AsyncClient() as client:
            async with sf() as session:
                report = await pipeline.run(session, http_client=client)

    assert "https://vistrict.example/paywall/member-only" not in report.batch_urls

    assert report.rejection_reasons.get("near_duplicate", 0) >= 1
    assert report.rejection_reasons.get("paywall_or_bot_block", 0) == 1
    assert report.rejection_reasons.get("enrichment_failed", 0) == 1
    assert report.articles_inserted == 0

    async with sf() as session:
        count = int((await session.scalar(select(func.count(Article.id)))) or 0)
        assert count == 1  # Only the pre-seeded clean row remains; ZERO orphan inserted!

    await engine.dispose()


# --- CLI Audit Quality Dry-Run & Apply ---


@pytest.mark.asyncio
async def test_cli_audit_quality_detects_and_prunes_legacy_junk_and_empty_clusters() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    now = datetime.now(UTC)
    async with sf() as session:
        src = Source(
            slug="audit_src",
            name="Audit Src",
            lang="vi",
            feed_url="https://audit.example/rss",
            feed_type="rss_trafilatura",
            default_topic="tech_ai",
            is_active=True,
        )
        session.add(src)
        await session.flush()

        c_good = EventCluster(
            id=uuid4(),
            canonical_title_vi=_VALID_VI_TITLE,
            primary_topic="tech_ai",
            first_seen_at=now,
            last_updated_at=now,
            vi_article_count=1,
            en_article_count=0,
            sentiment_pos_count=1,
            centroid_embedding=b"\x00" * 16,
        )
        c_junk = EventCluster(
            id=uuid4(),
            canonical_title_vi="404 Not Found",
            primary_topic="tech_ai",
            first_seen_at=now,
            last_updated_at=now,
            vi_article_count=1,
            en_article_count=0,
            sentiment_neu_count=1,
            centroid_embedding=b"\x00" * 16,
        )
        session.add_all([c_good, c_junk])
        await session.flush()

        session.add_all(
            [
                Article(
                    id=uuid4(),
                    source_id=src.id,
                    cluster_id=c_good.id,
                    canonical_url="https://audit.example/good",
                    content_hash="1" * 64,
                    lang="vi",
                    title=_VALID_VI_TITLE,
                    lead_excerpt="Tóm tắt hợp lệ.",
                    clean_content=_VALID_VI_BODY,
                    published_at=now,
                    topic="tech_ai",
                    sentiment_label="positive",
                    sentiment_score=0.9,
                    chunk_count=2,
                ),
                Article(
                    id=uuid4(),
                    source_id=src.id,
                    cluster_id=c_junk.id,
                    canonical_url="https://audit.example/bad",
                    content_hash="2" * 64,
                    lang="en",
                    title="404 Not Found",
                    lead_excerpt="Not found",
                    clean_content="Short broken content",
                    published_at=now,
                    topic="tech_ai",
                    sentiment_label="neutral",
                    sentiment_score=0.5,
                    chunk_count=0,
                ),
            ]
        )
        await session.commit()

    dry_report = await cmd_audit_quality(apply=False, session_factory=sf)
    assert dry_report["total_checked"] == 2
    assert dry_report["invalid_count"] == 1
    assert dry_report["deleted_count"] == 0

    with patch(
        "src.ingestion.cli.get_settings",
        return_value=Settings(app_env="test", qdrant_url=""),
    ):
        apply_report = await cmd_audit_quality(apply=True, session_factory=sf)
    assert apply_report["deleted_count"] == 1
    assert apply_report["clusters_removed"] == 1

    async with sf() as session:
        assert int((await session.scalar(select(func.count(Article.id)))) or 0) == 1
        assert int((await session.scalar(select(func.count(EventCluster.id)))) or 0) == 1

    await engine.dispose()


# --- BackgroundIngestionScheduler & /api/v1/system/health Integration ---


@pytest.mark.asyncio
async def test_scheduler_lifecycle_lock_guard_error_recovery_and_health_snapshot(
    tmp_path: Path,
) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'scheduler.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    lock = asyncio.Lock()
    settings = Settings(
        app_env="test",
        auto_ingest_enabled=True,
        auto_ingest_startup_delay_sec=0,
        auto_ingest_interval_minutes=15,
    )

    calls = {"count": 0}

    class _FakePipeline(AsyncIngestionPipeline):
        async def run(self, session: AsyncSession, **kwargs: Any) -> object:  # type: ignore[override]
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("Simulated transient failure")
            return await super().run(session, **kwargs)

    scheduler = BackgroundIngestionScheduler(
        settings=settings,
        ingest_lock=lock,
        session_factory=sf,
        pipeline_factory=lambda cfg: _FakePipeline(settings=cfg),
    )

    # 1. Busy lock prevents overlapping run
    async with lock:
        skipped = await scheduler.run_once(respect_schedule=True)
        assert skipped is None

    # 2. First run fails gracefully without crashing scheduler; consecutive_failures increments
    fail_res = await scheduler.run_once(respect_schedule=True)
    assert fail_res is None
    snap_after_fail = scheduler.snapshot()
    assert snap_after_fail.last_status == "failed"
    assert snap_after_fail.last_error is not None

    # 3. Second run recovers cleanly, auto-seeds 12 sources if empty, and clears error
    with respx.mock(assert_all_called=False) as mock_http:
        # Stub external RSS URLs to return empty RSS quickly
        mock_http.route().mock(
            return_value=httpx.Response(200, text='<?xml version="1.0"?><rss><channel/></rss>')
        )
        ok_report = await scheduler.run_once(respect_schedule=False)

    assert ok_report is not None
    assert ok_report.sources_attempted == 12
    snap_ok = scheduler.snapshot()
    assert snap_ok.enabled is True
    assert snap_ok.last_error is None
    assert snap_ok.last_run_id == ok_report.run_id

    # 4. Start & clean shutdown cancellation leave zero dangling tasks
    with respx.mock(assert_all_called=False) as mock_http_4:
        mock_http_4.route().mock(
            return_value=httpx.Response(200, text='<?xml version="1.0"?><rss><channel/></rss>')
        )
        scheduler.start()
        await asyncio.sleep(0.05)
        await scheduler.stop()
    assert scheduler.snapshot().next_run_at is None

    # 5. Health endpoint returns auto_ingest & rejection_reasons cleanly
    from src.db.session import get_db_session
    from src.main import app

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with sf() as s:
            yield s

    app.dependency_overrides[get_db_session] = _override_db
    app.state.ingestion_scheduler = scheduler
    mock_qdrant = {
        "exists": True,
        "collection_name": "omninews_chunks_v1",
        "status": "green",
        "vectors": ["dense"],
        "sparse_vectors": ["sparse"],
        "payload_indexes": [],
        "payload_index_types": {},
        "points_count": 0,
    }
    try:
        with patch("src.main.inspect_qdrant_collection", new=AsyncMock(return_value=mock_qdrant)):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                resp = await client.get("/api/v1/system/health")
    finally:
        app.dependency_overrides.clear()
        if hasattr(app.state, "ingestion_scheduler"):
            delattr(app.state, "ingestion_scheduler")

    assert resp.status_code == 200
    body = resp.json()
    assert body["auto_ingest"]["enabled"] is True
    assert body["auto_ingest"]["interval_minutes"] == 15
    assert "rejection_reasons" in body["last_ingestion"]

    await engine.dispose()
