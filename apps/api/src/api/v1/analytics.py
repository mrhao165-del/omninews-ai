import unicodedata
from datetime import timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy import ColumnElement, case, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.dependencies import get_trend_analytics_service
from src.api.v1.schemas import HourlySentimentBucket, PulseAnalyticsResponse
from src.core.config import get_settings
from src.core.read_cache import get_read_cache
from src.core.retention import (
    READ_CACHE_CONTROL_HEADER,
    READ_CACHE_TTL_SEC,
    compute_retention_cutoff,
    get_utc_now,
)
from src.db.models import Article, ArticleEntity, Entity
from src.db.session import get_db_session
from src.retrieval.schemas import TopicSlug, TrendQueryInput
from src.retrieval.sql_analytics import TrendAnalyticsService

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get(
    "/pulse",
    response_model=PulseAnalyticsResponse,
    summary="Get Bilingual Pulse dashboard statistics, hourly series, and top entities",
)
async def get_analytics_pulse(
    response: Response,
    hours: int = Query(default=24, ge=1, le=720),
    topic: Annotated[TopicSlug | None, Query()] = None,
    entity: str | None = Query(default=None, max_length=120),
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
    analytics_service: TrendAnalyticsService = Depends(get_trend_analytics_service),  # noqa: B008
) -> PulseAnalyticsResponse:
    """Serve Pulse Feed strip metrics combining TrendAnalyticsService with hourly trends."""
    settings = get_settings()
    now_utc = get_utc_now()
    max_hours = (
        min(
            analytics_service.settings.analytics_max_days_back,
            settings.news_retention_days,
        )
        * 24
    )
    eff_hours = max(1, min(hours, max_hours))
    use_cache = settings.app_env != "test"
    cache_key = f"pulse:v2:{eff_hours}:{topic or ''}:{(entity or '').strip().lower()}"
    response.headers["Cache-Control"] = READ_CACHE_CONTROL_HEADER
    if use_cache:
        cached = get_read_cache().get(cache_key)
        if isinstance(cached, PulseAnalyticsResponse):
            return cached
    topics_list: list[TopicSlug] = [topic] if topic is not None else []
    entities_list: list[str] = [entity.strip()] if (entity and entity.strip()) else []

    trend_report = await analytics_service.analyze_trends(
        session,
        TrendQueryInput(
            hours_back=eff_hours,
            topics=topics_list,
            entity_names=entities_list,
        ),
        reference_time=now_utc,
    )

    retention_cutoff = compute_retention_cutoff(now_utc, settings=settings)
    cutoff_hours_dt = max(retention_cutoff, now_utc - timedelta(hours=eff_hours))
    conditions: list[ColumnElement[bool]] = [Article.published_at >= cutoff_hours_dt]
    if topic is not None:
        conditions.append(Article.topic == topic)
    if entities_list:
        resolved_keys = analytics_service.canonicalizer.resolve_filter_keys(entities_list)
        raw_lower = [unicodedata.normalize("NFC", x).lower() for x in entities_list]
        ent_preds: list[ColumnElement[bool]] = [func.lower(Entity.canonical_name).in_(raw_lower)]
        if resolved_keys:
            ent_preds.append(Entity.normalized_key.in_(resolved_keys))
        matching_ids = (
            select(ArticleEntity.article_id)
            .join(Entity, Entity.id == ArticleEntity.entity_id)
            .where(or_(*ent_preds))
        )
        conditions.append(Article.id.in_(matching_ids))

    conn = await session.connection()
    if conn.dialect.name == "sqlite":
        hour_expr = func.strftime("%Y-%m-%dT%H:00:00Z", Article.published_at)
    else:
        hour_expr = func.to_char(
            func.date_trunc("hour", func.timezone("UTC", Article.published_at)),
            'YYYY-MM-DD"T"HH24:00:00Z',
        )

    vi_case = case((Article.lang == "vi", 1), else_=0)
    en_case = case((Article.lang == "en", 1), else_=0)
    pos_case = case((Article.sentiment_label == "positive", 1), else_=0)
    neu_case = case((Article.sentiment_label == "neutral", 1), else_=0)
    neg_case = case((Article.sentiment_label == "negative", 1), else_=0)

    hourly_stmt = (
        select(
            hour_expr.label("hour_utc"),
            func.count(Article.id).label("total"),
            func.coalesce(func.sum(vi_case), 0).label("vi_cnt"),
            func.coalesce(func.sum(en_case), 0).label("en_cnt"),
            func.coalesce(func.sum(pos_case), 0).label("pos"),
            func.coalesce(func.sum(neu_case), 0).label("neu"),
            func.coalesce(func.sum(neg_case), 0).label("neg"),
        )
        .where(*conditions)
        .group_by(hour_expr)
        .order_by(hour_expr.asc())
    )
    hourly_rows = (await session.execute(hourly_stmt)).all()
    hourly_series = [
        HourlySentimentBucket(
            hour_utc=str(r.hour_utc),
            total_articles=int(r.total or 0),
            vi_articles=int(r.vi_cnt or 0),
            en_articles=int(r.en_cnt or 0),
            positive_count=int(r.pos or 0),
            neutral_count=int(r.neu or 0),
            negative_count=int(r.neg or 0),
        )
        for r in hourly_rows
        if r.hour_utc is not None
    ]

    topic_row = (
        await session.execute(
            select(Article.topic, func.count(Article.id).label("cnt"))
            .where(*conditions)
            .group_by(Article.topic)
            .order_by(func.count(Article.id).desc(), Article.topic.asc())
            .limit(1)
        )
    ).first()
    fastest_topic = str(topic_row.topic) if topic_row is not None else None

    result = PulseAnalyticsResponse(
        window_hours=eff_hours,
        window_days=trend_report.window_days,
        cutoff_utc=trend_report.cutoff_utc,
        reference_utc=trend_report.reference_utc,
        resolved_entity_keys=trend_report.resolved_entity_keys,
        total_articles=trend_report.total_articles,
        fastest_growing_topic=fastest_topic,
        vi_breakdown=trend_report.vi_breakdown,
        en_breakdown=trend_report.en_breakdown,
        sentiment_divergence_pct=trend_report.sentiment_divergence_pct,
        hourly_series=hourly_series,
        daily_series=trend_report.daily_series,
        top_entities=trend_report.top_entities,
        top_clusters=trend_report.top_clusters,
        duration_ms=trend_report.duration_ms,
        summary_markdown_vi=trend_report.summary_markdown_vi,
    )
    if use_cache:
        get_read_cache().set(cache_key, result, ttl_sec=READ_CACHE_TTL_SEC)
    return result
