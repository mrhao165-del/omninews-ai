from typing import TypedDict

from sqlalchemy import update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import Source


class SourceSeedRow(TypedDict):
    slug: str
    name: str
    lang: str
    feed_url: str
    feed_type: str
    default_topic: str
    trust_tier: int
    poll_interval_minutes: int
    is_active: bool


DEFAULT_SOURCES: list[SourceSeedRow] = [
    # 6 Vietnamese Sources
    {
        "slug": "vnexpress_kinhdoanh",
        "name": "VnExpress Kinh Doanh",
        "lang": "vi",
        "feed_url": "https://vnexpress.net/rss/kinh-doanh.rss",
        "feed_type": "rss_trafilatura",
        "default_topic": "business",
        "trust_tier": 1,
        "poll_interval_minutes": 30,
        "is_active": True,
    },
    {
        "slug": "vnexpress_sohoa",
        "name": "VnExpress Số Hóa",
        "lang": "vi",
        "feed_url": "https://vnexpress.net/rss/so-hoa.rss",
        "feed_type": "rss_trafilatura",
        "default_topic": "tech_ai",
        "trust_tier": 1,
        "poll_interval_minutes": 30,
        "is_active": True,
    },
    {
        "slug": "vnexpress_thegioi",
        "name": "VnExpress Thế Giới",
        "lang": "vi",
        "feed_url": "https://vnexpress.net/rss/the-gioi.rss",
        "feed_type": "rss_trafilatura",
        "default_topic": "world",
        "trust_tier": 1,
        "poll_interval_minutes": 30,
        "is_active": True,
    },
    {
        "slug": "cafef_thitruong",
        "name": "CafeF Thị Trường",
        "lang": "vi",
        "feed_url": "https://cafef.vn/thi-truong-chung-khoan.rss",
        "feed_type": "rss_trafilatura",
        "default_topic": "finance_macro",
        "trust_tier": 1,
        "poll_interval_minutes": 30,
        "is_active": True,
    },
    {
        "slug": "tuoitre_congnghe",
        "name": "Tuổi Trẻ Nhịp Sống Số",
        "lang": "vi",
        "feed_url": "https://tuoitre.vn/rss/nhip-song-so.rss",
        "feed_type": "rss_trafilatura",
        "default_topic": "tech_ai",
        "trust_tier": 1,
        "poll_interval_minutes": 45,
        "is_active": True,
    },
    {
        "slug": "vneconomy_taichinh",
        "name": "VnEconomy Tài Chính",
        "lang": "vi",
        "feed_url": "https://vneconomy.vn/tai-chinh.rss",
        "feed_type": "rss_trafilatura",
        "default_topic": "finance_macro",
        "trust_tier": 1,
        "poll_interval_minutes": 45,
        "is_active": True,
    },
    # 6 International (English) Sources
    {
        "slug": "aljazeera_world",
        "name": "Al Jazeera World & Economy",
        "lang": "en",
        "feed_url": "https://www.aljazeera.com/xml/rss/all.xml",
        "feed_type": "rss_trafilatura",
        "default_topic": "world",
        "trust_tier": 1,
        "poll_interval_minutes": 30,
        "is_active": True,
    },
    {
        "slug": "cnbc_finance_tech",
        "name": "CNBC Top Finance & Tech",
        "lang": "en",
        "feed_url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=19854910",
        "feed_type": "rss_trafilatura",
        "default_topic": "finance_macro",
        "trust_tier": 1,
        "poll_interval_minutes": 30,
        "is_active": True,
    },
    {
        "slug": "techcrunch_ai",
        "name": "TechCrunch",
        "lang": "en",
        "feed_url": "https://techcrunch.com/feed/",
        "feed_type": "rss_trafilatura",
        "default_topic": "business",
        "trust_tier": 1,
        "poll_interval_minutes": 30,
        "is_active": True,
    },
    {
        "slug": "theverge_ai",
        "name": "The Verge AI",
        "lang": "en",
        "feed_url": "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml",
        "feed_type": "rss_trafilatura",
        "default_topic": "tech_ai",
        "trust_tier": 1,
        "poll_interval_minutes": 45,
        "is_active": True,
    },
    {
        "slug": "hackernews_top",
        "name": "Hacker News Top",
        "lang": "en",
        "feed_url": "https://hacker-news.firebaseio.com/v0/topstories.json",
        "feed_type": "hackernews_api",
        "default_topic": "tech_ai",
        "trust_tier": 2,
        "poll_interval_minutes": 60,
        "is_active": True,
    },
    {
        "slug": "arxiv_cs_ai",
        "name": "ArXiv CS.AI & CS.CL",
        "lang": "en",
        "feed_url": (
            "https://export.arxiv.org/api/query?"
            "search_query=cat:cs.AI+OR+cat:cs.CL&sortBy=submittedDate"
            "&sortOrder=descending&max_results=25"
        ),
        "feed_type": "arxiv_atom",
        "default_topic": "tech_ai",
        "trust_tier": 1,
        "poll_interval_minutes": 720,
        "is_active": True,
    },
]


async def seed_default_sources(session: AsyncSession) -> int:
    """Idempotently upsert the 12 default bilingual news sources."""
    dialect = session.bind.dialect.name if session.bind is not None else "postgresql"

    for row in DEFAULT_SOURCES:
        if dialect == "sqlite":
            sqlite_stmt = sqlite_insert(Source).values(**row)
            sqlite_stmt = sqlite_stmt.on_conflict_do_update(
                index_elements=["slug"],
                set_={
                    "name": sqlite_stmt.excluded.name,
                    "lang": sqlite_stmt.excluded.lang,
                    "feed_url": sqlite_stmt.excluded.feed_url,
                    "feed_type": sqlite_stmt.excluded.feed_type,
                    "default_topic": sqlite_stmt.excluded.default_topic,
                    "trust_tier": sqlite_stmt.excluded.trust_tier,
                    "poll_interval_minutes": sqlite_stmt.excluded.poll_interval_minutes,
                    "is_active": sqlite_stmt.excluded.is_active,
                },
            )
            await session.execute(sqlite_stmt)
        else:
            pg_stmt = pg_insert(Source).values(**row)
            pg_stmt = pg_stmt.on_conflict_do_update(
                index_elements=["slug"],
                set_={
                    "name": pg_stmt.excluded.name,
                    "lang": pg_stmt.excluded.lang,
                    "feed_url": pg_stmt.excluded.feed_url,
                    "feed_type": pg_stmt.excluded.feed_type,
                    "default_topic": pg_stmt.excluded.default_topic,
                    "trust_tier": pg_stmt.excluded.trust_tier,
                    "poll_interval_minutes": pg_stmt.excluded.poll_interval_minutes,
                    "is_active": pg_stmt.excluded.is_active,
                },
            )
            await session.execute(pg_stmt)

    active_slugs = [row["slug"] for row in DEFAULT_SOURCES]
    await session.execute(
        update(Source).where(Source.slug.notin_(active_slugs)).values(is_active=False)
    )
    await session.commit()
    return len(DEFAULT_SOURCES)
