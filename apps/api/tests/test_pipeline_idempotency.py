from datetime import UTC, datetime, timedelta

import httpx
import pytest
import respx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.core.config import Settings
from src.db.base import Base
from src.db.models import Article, Source
from src.ingestion.pipeline import AsyncIngestionPipeline
from src.ingestion.sanitizer import contains_forbidden_artifacts

MOCK_RSS_VI = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Mock VI News</title>
    <item>
      <title>Doanh nghiệp Việt tăng đầu tư hạ tầng AI năm 2026</title>
      <link>https://mocknews.vn/ai-ha-tang?utm_source=rss</link>
      <pubDate>Fri, 27 Nov 2026 08:00:00 GMT</pubDate>
      <description>Doanh nghiệp đẩy mạnh đầu tư GPU và mô hình AI.</description>
    </item>
    <item>
      <title>Tin ngắn không đủ độ dài</title>
      <link>https://mocknews.vn/tin-ngan</link>
      <pubDate>Fri, 27 Nov 2026 07:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>"""

MOCK_RSS_EN = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Mock EN Tech</title>
    <item>
      <title>Semiconductor Supply Chains Shift Toward Southeast Asia</title>
      <link>https://mocktech.com/chips-sea?fbclid=xyz</link>
      <pubDate>Fri, 27 Nov 2026 09:30:00 GMT</pubDate>
      <description>Global foundries expand packaging hubs across Vietnam and Malaysia.</description>
    </item>
  </channel>
</rss>"""

MOCK_HTML_VI = """<html><head><title>Doanh nghiệp Việt tăng đầu tư hạ tầng AI</title></head>
<body><article>
<h1>Doanh nghiệp Việt tăng đầu tư hạ tầng AI năm 2026</h1>
<script>console.log("bad")</script>
<p>Theo khảo sát mới nhất tại Hà Nội và TP.HCM, các tập đoàn công nghệ trong nước đã tăng
mạnh ngân sách đầu tư cho cụm máy chủ AI, trung tâm dữ liệu xanh và đội ngũ kỹ sư học máy.</p>
<p>Nhiều chuyên gia đánh giá việc làm chủ quy trình tối ưu mô hình ngôn ngữ nhỏ gọn trên CPU
và hạ tầng đám mây lai giúp doanh nghiệp tiết kiệm tới 60% chi phí vận hành thực tế.</p>
<p>Minh Hoàng</p>
</article></body></html>"""

MOCK_HTML_SHORT = """<html><body><article><p>Quá ngắn.</p></article></body></html>"""

MOCK_HTML_EN = """<html><head><title>Semiconductor Supply Chains Shift</title></head>
<body><article>
<h1>Semiconductor Supply Chains Shift Toward Southeast Asia</h1>
<p>Major semiconductor packaging and testing providers announced new multi-billion-dollar
facilities across Southeast Asia, citing resilient logistics and engineering talent pools.</p>
<p>Analysts expect regional exports of advanced AI server assemblies and power-management chips
to grow substantially over the next four quarters as hyperscalers diversify capacity.</p>
</article></body></html>"""


@pytest.mark.asyncio
async def test_pipeline_fault_isolation_circuit_breaker_and_schedule() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with session_factory() as session:
        session.add_all(
            [
                Source(
                    slug="mock_vi",
                    name="Mock VI",
                    lang="vi",
                    feed_url="https://mocknews.vn/rss.xml",
                    feed_type="rss_trafilatura",
                    default_topic="tech_ai",
                    poll_interval_minutes=30,
                ),
                Source(
                    slug="mock_en",
                    name="Mock EN",
                    lang="en",
                    feed_url="https://mocktech.com/rss.xml",
                    feed_type="rss_trafilatura",
                    default_topic="tech_ai",
                    poll_interval_minutes=30,
                ),
                Source(
                    slug="broken_feed",
                    name="Broken Feed",
                    lang="en",
                    feed_url="https://broken.invalid/rss.xml",
                    feed_type="rss_trafilatura",
                    default_topic="world",
                    poll_interval_minutes=30,
                ),
            ]
        )
        await session.commit()

    settings = Settings(app_env="test", ingest_min_content_chars=150)
    pipeline = AsyncIngestionPipeline(settings=settings)

    with respx.mock(assert_all_called=False) as mock_http:
        mock_http.get("https://mocknews.vn/rss.xml").mock(
            return_value=httpx.Response(200, text=MOCK_RSS_VI)
        )
        mock_http.get("https://mocktech.com/rss.xml").mock(
            return_value=httpx.Response(200, text=MOCK_RSS_EN)
        )
        broken_route = mock_http.get("https://broken.invalid/rss.xml").mock(
            return_value=httpx.Response(500, text="Server Error")
        )
        mock_http.get("https://mocknews.vn/ai-ha-tang").mock(
            return_value=httpx.Response(200, text=MOCK_HTML_VI)
        )
        mock_http.get("https://mocknews.vn/tin-ngan").mock(
            return_value=httpx.Response(200, text=MOCK_HTML_SHORT)
        )
        mock_http.get("https://mocktech.com/chips-sea").mock(
            return_value=httpx.Response(200, text=MOCK_HTML_EN)
        )

        async with httpx.AsyncClient() as client:
            async with session_factory() as session:
                report1 = await pipeline.run(session, http_client=client)

            assert report1.sources_attempted == 3
            assert report1.sources_succeeded == 2
            assert "broken_feed" in report1.source_errors
            assert report1.articles_inserted == 2
            assert report1.rejected_short_or_invalid == 1

            # Second & third runs push broken_feed to 3 failures while inserting 0 duplicates
            async with session_factory() as session:
                report2 = await pipeline.run(session, http_client=client)
            assert report2.articles_inserted == 0
            assert report2.duplicates_skipped == 2

            async with session_factory() as session:
                await pipeline.run(session, http_client=client)
            assert broken_route.call_count == 3

            # Fourth run WITHOUT force must trip circuit breaker and NOT call broken_feed over HTTP
            async with session_factory() as session:
                report4 = await pipeline.run(session, http_client=client)
            assert broken_route.call_count == 3
            assert report4.sources_attempted == 2
            assert "CircuitBreakerOpen" in report4.source_errors["broken_feed"]

            # Scheduled run must skip sources fetched just moments ago (< 30 min poll_interval)
            async with session_factory() as session:
                report_sched = await pipeline.run(
                    session, respect_schedule=True, http_client=client
                )
            assert report_sched.sources_attempted == 0

            # If last_fetched_at is older than poll_interval, scheduled run picks it up again
            async with session_factory() as session:
                vi_src = await session.scalar(select(Source).where(Source.slug == "mock_vi"))
                assert vi_src is not None
                vi_src.last_fetched_at = datetime.now(UTC) - timedelta(minutes=31)
                await session.commit()

                report_sched2 = await pipeline.run(
                    session, respect_schedule=True, http_client=client
                )
            assert report_sched2.sources_attempted == 1

    async with session_factory() as session:
        rows = list((await session.scalars(select(Article))).all())
        assert len(rows) == 2
        vi_article = next(r for r in rows if r.lang == "vi")
        assert vi_article.author == "Minh Hoàng"
        for row in rows:
            assert not contains_forbidden_artifacts(row.clean_content)
            assert row.published_at is not None

    await engine.dispose()
