import math
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, cast
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import ColumnElement, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.agent.graph import OmniNewsAgentRuntime
from src.api.dependencies import get_agent_runtime
from src.api.v1.schemas import (
    EventArticleItem,
    EventClusterDetailResponse,
    EventClusterSummary,
    EventComparisonSummary,
    EventEntityBadge,
    EventListResponse,
    EventSourcePreview,
)
from src.core.config import get_settings
from src.core.read_cache import get_read_cache
from src.db.models import Article, ArticleEntity, Entity, EventCluster, Source
from src.db.session import get_db_session
from src.nlp.schemas import SentimentLabel
from src.retrieval.schemas import LangCode, LangSentimentBreakdown, TopicSlug

router = APIRouter(prefix="/events", tags=["Events & Clusters"])

_VALID_TOPICS: frozenset[str] = frozenset({"tech_ai", "finance_macro", "business", "world"})
_VALID_SENTIMENTS: frozenset[str] = frozenset({"positive", "neutral", "negative"})


def _utc_iso(dt: datetime) -> str:
    aware = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return aware.strftime("%Y-%m-%dT%H:%M:%SZ")


def _coverage_label(vi_cnt: int, en_cnt: int) -> Literal["bilingual", "vi_only", "en_only"]:
    if vi_cnt > 0 and en_cnt > 0:
        return "bilingual"
    if en_cnt > 0 and vi_cnt == 0:
        return "en_only"
    return "vi_only"


def _escape_like(raw: str) -> str:
    return raw.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _pct(part: int, total: int) -> float:
    return 0.0 if total <= 0 else round((float(part) / float(total)) * 100.0, 2)


def _compute_lang_breakdown(
    articles: list[EventArticleItem], lang: LangCode
) -> LangSentimentBreakdown:
    subset = [a for a in articles if a.lang == lang]
    tot = len(subset)
    pos = sum(1 for a in subset if a.sentiment_label == "positive")
    neu = sum(1 for a in subset if a.sentiment_label == "neutral")
    neg = sum(1 for a in subset if a.sentiment_label == "negative")
    return LangSentimentBreakdown(
        lang=lang,
        total_articles=tot,
        positive_count=pos,
        neutral_count=neu,
        negative_count=neg,
        positive_pct=_pct(pos, tot),
        neutral_pct=_pct(neu, tot),
        negative_pct=_pct(neg, tot),
    )


@router.get(
    "",
    response_model=EventListResponse,
    summary="List paginated cross-lingual EventClusters with filters",
)
async def list_events(
    response: Response,
    page: int = Query(default=1, ge=1, le=500),
    page_size: int = Query(default=20, ge=1, le=50),
    topic: Annotated[TopicSlug | None, Query()] = None,
    lang_coverage: Literal["all", "bilingual", "en_only", "vi_only"] = Query(default="all"),
    sentiment: Annotated[SentimentLabel | None, Query()] = None,
    entity: str | None = Query(default=None, max_length=120),
    hours: int = Query(default=168, ge=1, le=720),
    q: str | None = Query(default=None, max_length=200),
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
    runtime: OmniNewsAgentRuntime = Depends(get_agent_runtime),  # noqa: B008
) -> EventListResponse:
    """Return filtered, paginated cross-lingual event clusters without N+1 queries."""
    use_cache = get_settings().app_env != "test"
    cache_key = (
        f"events:v1:{page}:{page_size}:{topic or ''}:{lang_coverage}:"
        f"{sentiment or ''}:{(entity or '').strip().lower()}:{hours}:{(q or '').strip().lower()}"
    )
    if use_cache:
        response.headers["Cache-Control"] = "public, max-age=15, stale-while-revalidate=30"
        cached = get_read_cache().get(cache_key)
        if isinstance(cached, EventListResponse):
            return cached
    cutoff_dt = datetime.now(UTC) - timedelta(hours=hours)
    conditions: list[ColumnElement[bool]] = [EventCluster.last_updated_at >= cutoff_dt]

    if topic is not None:
        conditions.append(EventCluster.primary_topic == topic)

    if lang_coverage == "bilingual":
        conditions.append(EventCluster.vi_article_count > 0)
        conditions.append(EventCluster.en_article_count > 0)
    elif lang_coverage == "en_only":
        conditions.append(EventCluster.en_article_count > 0)
        conditions.append(EventCluster.vi_article_count == 0)
    elif lang_coverage == "vi_only":
        conditions.append(EventCluster.vi_article_count > 0)
        conditions.append(EventCluster.en_article_count == 0)

    if sentiment == "positive":
        conditions.append(EventCluster.sentiment_pos_count > EventCluster.sentiment_neg_count)
        conditions.append(EventCluster.sentiment_pos_count > EventCluster.sentiment_neu_count)
    elif sentiment == "negative":
        conditions.append(EventCluster.sentiment_neg_count > EventCluster.sentiment_pos_count)
        conditions.append(EventCluster.sentiment_neg_count > EventCluster.sentiment_neu_count)
    elif sentiment == "neutral":
        conditions.append(
            or_(
                EventCluster.sentiment_pos_count <= EventCluster.sentiment_neg_count,
                EventCluster.sentiment_pos_count <= EventCluster.sentiment_neu_count,
            )
        )
        conditions.append(
            or_(
                EventCluster.sentiment_neg_count <= EventCluster.sentiment_pos_count,
                EventCluster.sentiment_neg_count <= EventCluster.sentiment_neu_count,
            )
        )

    if entity and entity.strip():
        clean_ent = entity.strip()
        resolved_keys = runtime.analytics_service.canonicalizer.resolve_filter_keys([clean_ent])
        ent_preds: list[ColumnElement[bool]] = [
            func.lower(Entity.canonical_name) == clean_ent.lower()
        ]
        if resolved_keys:
            ent_preds.append(Entity.normalized_key.in_(resolved_keys))
        matching_clusters = (
            select(Article.cluster_id)
            .join(ArticleEntity, ArticleEntity.article_id == Article.id)
            .join(Entity, Entity.id == ArticleEntity.entity_id)
            .where(Article.cluster_id.is_not(None), or_(*ent_preds))
        )
        conditions.append(EventCluster.id.in_(matching_clusters))

    if q and q.strip():
        pattern = f"%{_escape_like(q.strip())}%"
        matching_title_clusters = select(Article.cluster_id).where(
            Article.cluster_id.is_not(None),
            Article.title.ilike(pattern, escape="\\"),
        )
        conditions.append(
            or_(
                EventCluster.canonical_title_vi.ilike(pattern, escape="\\"),
                EventCluster.id.in_(matching_title_clusters),
            )
        )

    offset = (page - 1) * page_size
    stmt = (
        select(EventCluster, func.count(EventCluster.id).over().label("_total_cnt"))
        .where(*conditions)
        .order_by(EventCluster.last_updated_at.desc())
        .offset(offset)
        .limit(page_size)
    )
    page_rows = (await session.execute(stmt)).all()
    if not page_rows:
        total = (
            int((await session.scalar(select(func.count(EventCluster.id)).where(*conditions))) or 0)
            if offset > 0
            else 0
        )
        empty_resp = EventListResponse(
            items=[], total=total, page=page, page_size=page_size, has_next=False
        )
        if use_cache:
            get_read_cache().set(cache_key, empty_resp, ttl_sec=45.0)
        return empty_resp

    total = int(page_rows[0][1] or 0)
    clusters = [row[0] for row in page_rows]

    cluster_ids = [c.id for c in clusters]

    # Batch Query 1: distinct source outlets contributing to fetched clusters
    src_rows = (
        await session.execute(
            select(Article.cluster_id, Source.name, Source.lang)
            .join(Source, Source.id == Article.source_id)
            .where(Article.cluster_id.in_(cluster_ids))
            .distinct()
        )
    ).all()
    sources_by_cluster: dict[UUID, list[EventSourcePreview]] = defaultdict(list)
    for row in src_rows:
        if row.cluster_id is None:
            continue
        lang_code: LangCode = "vi" if str(row.lang) == "vi" else "en"
        sources_by_cluster[row.cluster_id].append(
            EventSourcePreview(source_name=str(row.name), lang=lang_code)
        )

    # Batch Query 2: top canonical entities per cluster ranked by mention frequency
    ent_rows = (
        await session.execute(
            select(
                Article.cluster_id,
                Entity.normalized_key,
                Entity.canonical_name,
                Entity.entity_type,
                func.count(func.distinct(Article.id)).label("art_cnt"),
            )
            .join(ArticleEntity, ArticleEntity.article_id == Article.id)
            .join(Entity, Entity.id == ArticleEntity.entity_id)
            .where(Article.cluster_id.in_(cluster_ids))
            .group_by(
                Article.cluster_id,
                Entity.normalized_key,
                Entity.canonical_name,
                Entity.entity_type,
            )
            .order_by(
                func.count(func.distinct(Article.id)).desc(),
                Entity.normalized_key.asc(),
            )
        )
    ).all()
    entities_by_cluster: dict[UUID, list[EventEntityBadge]] = defaultdict(list)
    for ent_row in ent_rows:
        if ent_row.cluster_id is None or len(entities_by_cluster[ent_row.cluster_id]) >= 5:
            continue
        entities_by_cluster[ent_row.cluster_id].append(
            EventEntityBadge(
                normalized_key=str(ent_row.normalized_key),
                canonical_name=str(ent_row.canonical_name),
                entity_type=str(ent_row.entity_type),
            )
        )

    items: list[EventClusterSummary] = []
    for cl in clusters:
        src_list = sorted(
            sources_by_cluster.get(cl.id, []),
            key=lambda s: (s.lang, s.source_name),
        )
        items.append(
            EventClusterSummary(
                cluster_id=cl.id,
                canonical_title_vi=cl.canonical_title_vi,
                summary_vi=cl.summary_vi,
                primary_topic=cl.primary_topic
                if cl.primary_topic in _VALID_TOPICS
                else cl.primary_topic,
                first_seen_at=_utc_iso(cl.first_seen_at),
                last_updated_at=_utc_iso(cl.last_updated_at),
                vi_article_count=cl.vi_article_count,
                en_article_count=cl.en_article_count,
                total_articles=cl.vi_article_count + cl.en_article_count,
                lang_coverage=_coverage_label(cl.vi_article_count, cl.en_article_count),
                sentiment_pos_count=cl.sentiment_pos_count,
                sentiment_neu_count=cl.sentiment_neu_count,
                sentiment_neg_count=cl.sentiment_neg_count,
                sources=src_list,
                top_entities=entities_by_cluster.get(cl.id, []),
            )
        )

    result = EventListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        has_next=(offset + len(items)) < total,
    )
    if use_cache:
        get_read_cache().set(cache_key, result, ttl_sec=45.0)
    return result


@router.get(
    "/{cluster_id}",
    response_model=EventClusterDetailResponse,
    summary="Get full cross-lingual timeline and VI vs EN comparison for an EventCluster",
)
async def get_event_detail(
    cluster_id: UUID,
    response: Response,
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> EventClusterDetailResponse:
    """Return cluster timeline ordered chronologically plus domestic vs international analysis."""
    use_cache = get_settings().app_env != "test"
    detail_cache_key = f"event_detail:v1:{cluster_id}"
    if use_cache:
        response.headers["Cache-Control"] = "public, max-age=15, stale-while-revalidate=30"
        cached_detail = get_read_cache().get(detail_cache_key)
        if isinstance(cached_detail, EventClusterDetailResponse):
            return cached_detail

    cluster = await session.scalar(select(EventCluster).where(EventCluster.id == cluster_id))
    if cluster is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"EventCluster '{cluster_id}' not found.",
        )

    art_rows = (
        await session.execute(
            select(Article, Source)
            .join(Source, Source.id == Article.source_id)
            .where(Article.cluster_id == cluster_id)
            .order_by(Article.published_at.asc())
        )
    ).all()

    article_ids = [row.Article.id for row in art_rows]
    ent_by_art: dict[UUID, list[EventEntityBadge]] = defaultdict(list)
    ent_freq: dict[str, tuple[int, EventEntityBadge]] = {}
    vi_entity_keys: set[str] = set()
    en_entity_keys: set[str] = set()
    art_lang_map: dict[UUID, LangCode] = {
        row.Article.id: ("vi" if row.Article.lang == "vi" else "en") for row in art_rows
    }

    if article_ids:
        ent_rows = (
            await session.execute(
                select(
                    ArticleEntity.article_id,
                    Entity.normalized_key,
                    Entity.canonical_name,
                    Entity.entity_type,
                )
                .join(Entity, Entity.id == ArticleEntity.entity_id)
                .where(ArticleEntity.article_id.in_(article_ids))
                .order_by(ArticleEntity.confidence.desc(), Entity.normalized_key.asc())
            )
        ).all()
        for erow in ent_rows:
            badge = EventEntityBadge(
                normalized_key=str(erow.normalized_key),
                canonical_name=str(erow.canonical_name),
                entity_type=str(erow.entity_type),
            )
            ent_by_art[erow.article_id].append(badge)
            prev_cnt, _ = ent_freq.get(badge.normalized_key, (0, badge))
            ent_freq[badge.normalized_key] = (prev_cnt + 1, badge)
            if art_lang_map.get(erow.article_id) == "vi":
                vi_entity_keys.add(badge.normalized_key)
            else:
                en_entity_keys.add(badge.normalized_key)

    articles: list[EventArticleItem] = []
    seen_sources: dict[tuple[str, LangCode], EventSourcePreview] = {}
    earliest_vi_dt: datetime | None = None
    earliest_en_dt: datetime | None = None

    for row in art_rows:
        art = row.Article
        src = row.Source
        lang_code: LangCode = "vi" if art.lang == "vi" else "en"
        pub_aware = (
            art.published_at.replace(tzinfo=UTC)
            if art.published_at.tzinfo is None
            else art.published_at.astimezone(UTC)
        )
        if lang_code == "vi" and earliest_vi_dt is None:
            earliest_vi_dt = pub_aware
        if lang_code == "en" and earliest_en_dt is None:
            earliest_en_dt = pub_aware

        seen_sources[(src.name, lang_code)] = EventSourcePreview(
            source_name=src.name, lang=lang_code
        )
        sent_label: SentimentLabel = (
            cast(SentimentLabel, art.sentiment_label)
            if art.sentiment_label in _VALID_SENTIMENTS
            else "neutral"
        )
        articles.append(
            EventArticleItem(
                article_id=art.id,
                source_slug=src.slug,
                source_name=src.name,
                lang=lang_code,
                title=art.title,
                url=art.canonical_url,
                author=art.author,
                published_at=_utc_iso(pub_aware),
                topic=art.topic,
                sentiment_label=sent_label,
                sentiment_score=round(float(art.sentiment_score), 4),
                lead_excerpt=art.lead_excerpt or art.clean_content[:320],
                entities=ent_by_art.get(art.id, []),
            )
        )

    top_badges = [
        item[1]
        for item in sorted(ent_freq.values(), key=lambda x: (-x[0], x[1].normalized_key))[:6]
    ]
    shared_keys = sorted(vi_entity_keys & en_entity_keys)
    shared_badges = [ent_freq[k][1] for k in shared_keys if k in ent_freq]

    vi_b = _compute_lang_breakdown(articles, "vi")
    en_b = _compute_lang_breakdown(articles, "en")
    if vi_b.total_articles > 0 and en_b.total_articles > 0:
        vi_net = vi_b.positive_pct - vi_b.negative_pct
        en_net = en_b.positive_pct - en_b.negative_pct
        divergence = round(abs(vi_net - en_net), 2)
    else:
        divergence = 0.0

    lag_minutes: float | None = None
    if earliest_en_dt is not None and earliest_vi_dt is not None:
        lag_minutes = round(
            math.fabs((earliest_vi_dt - earliest_en_dt).total_seconds()) / 60.0,
            1,
        )

    cluster_summary = EventClusterSummary(
        cluster_id=cluster.id,
        canonical_title_vi=cluster.canonical_title_vi,
        summary_vi=cluster.summary_vi,
        primary_topic=cluster.primary_topic,
        first_seen_at=_utc_iso(cluster.first_seen_at),
        last_updated_at=_utc_iso(cluster.last_updated_at),
        vi_article_count=cluster.vi_article_count,
        en_article_count=cluster.en_article_count,
        total_articles=cluster.vi_article_count + cluster.en_article_count,
        lang_coverage=_coverage_label(cluster.vi_article_count, cluster.en_article_count),
        sentiment_pos_count=cluster.sentiment_pos_count,
        sentiment_neu_count=cluster.sentiment_neu_count,
        sentiment_neg_count=cluster.sentiment_neg_count,
        sources=sorted(seen_sources.values(), key=lambda s: (s.lang, s.source_name)),
        top_entities=top_badges,
    )
    comparison = EventComparisonSummary(
        vi_breakdown=vi_b,
        en_breakdown=en_b,
        sentiment_divergence_pct=divergence,
        earliest_lang=articles[0].lang if articles else None,
        earliest_source=articles[0].source_name if articles else None,
        lag_minutes_between_en_and_vi=lag_minutes,
        shared_entities=shared_badges,
    )
    detail_result = EventClusterDetailResponse(
        cluster=cluster_summary,
        articles=articles,
        comparison=comparison,
    )
    if use_cache:
        get_read_cache().set(detail_cache_key, detail_result, ttl_sec=45.0)
    return detail_result
