"""Individual 7-day rolling news feed endpoint (GET /api/v1/articles)."""

from __future__ import annotations

import unicodedata
from datetime import datetime, timedelta
from typing import Annotated, Literal, cast

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy import ColumnElement, exists, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.v1.schemas import ArticleFeedItem, ArticleListResponse
from src.core.config import get_settings
from src.core.read_cache import get_read_cache
from src.core.retention import (
    READ_CACHE_CONTROL_HEADER,
    READ_CACHE_TTL_SEC,
    compute_retention_cutoff,
    ensure_utc,
    get_utc_now,
)
from src.db.models import Article, ArticleEntity, Entity, Source
from src.db.session import get_db_session
from src.nlp.canonicalizer import EntityCanonicalizer
from src.nlp.schemas import SentimentLabel
from src.retrieval.schemas import LangCode, TopicSlug

router = APIRouter(prefix="/articles", tags=["Articles"])
_CANONICALIZER = EntityCanonicalizer()
_VALID_SENTIMENTS: frozenset[str] = frozenset({"positive", "neutral", "negative"})


def _utc_iso(dt_val: datetime) -> str:
    return ensure_utc(dt_val).strftime("%Y-%m-%dT%H:%M:%SZ")


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


@router.get(
    "",
    response_model=ArticleListResponse,
    summary="List individual bilingual news articles within the 7-day rolling window",
)
async def list_articles(
    response: Response,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=50),
    hours: int = Query(default=168, ge=1, le=168),
    lang: Literal["vi", "en"] | None = Query(default=None),
    topic: Annotated[TopicSlug | None, Query()] = None,
    sentiment: Annotated[SentimentLabel | None, Query()] = None,
    entity: str | None = Query(default=None, max_length=120),
    q: str | None = Query(default=None, max_length=160),
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> ArticleListResponse:
    """Return individual articles (including unclustered / unembedded rows) ordered newest-first."""
    settings = get_settings()
    response.headers["Cache-Control"] = READ_CACHE_CONTROL_HEADER

    norm_entity = unicodedata.normalize("NFC", entity).strip() if entity else ""
    norm_q = unicodedata.normalize("NFC", q).strip() if q else ""

    cache_key = (
        f"articles:v1:{page}:{page_size}:{hours}:{lang or ''}:{topic or ''}:"
        f"{sentiment or ''}:{norm_entity.lower()}:{norm_q.lower()}"
    )
    use_cache = settings.app_env != "test"
    if use_cache:
        cached = get_read_cache().get(cache_key)
        if isinstance(cached, ArticleListResponse):
            return cached

    now_utc = get_utc_now()
    retention_cutoff = compute_retention_cutoff(now_utc, settings=settings)
    requested_cutoff = now_utc - timedelta(hours=hours)
    cutoff_dt = max(retention_cutoff, requested_cutoff)

    conditions: list[ColumnElement[bool]] = [Article.published_at >= cutoff_dt]

    if lang is not None:
        conditions.append(Article.lang == lang)

    if topic is not None:
        conditions.append(Article.topic == topic)

    if sentiment is not None:
        conditions.append(Article.sentiment_label == sentiment)

    if norm_entity:
        resolved_keys = _CANONICALIZER.resolve_filter_keys([norm_entity])
        raw_lower = norm_entity.lower()
        ent_preds: list[ColumnElement[bool]] = [func.lower(Entity.canonical_name) == raw_lower]
        if resolved_keys:
            ent_preds.append(Entity.normalized_key.in_(resolved_keys))
        conditions.append(
            exists(
                select(1)
                .select_from(ArticleEntity)
                .join(Entity, Entity.id == ArticleEntity.entity_id)
                .where(
                    ArticleEntity.article_id == Article.id,
                    or_(*ent_preds),
                )
            )
        )

    if norm_q:
        like_pat = f"%{_escape_like(norm_q)}%"
        conditions.append(
            or_(
                Article.title.ilike(like_pat, escape="\\"),
                Article.lead_excerpt.ilike(like_pat, escape="\\"),
            )
        )

    total = int((await session.scalar(select(func.count(Article.id)).where(*conditions))) or 0)
    if total == 0:
        empty_res = ArticleListResponse(
            items=[],
            total=0,
            page=page,
            page_size=page_size,
            has_next=False,
        )
        if use_cache:
            get_read_cache().set(cache_key, empty_res, ttl_sec=READ_CACHE_TTL_SEC)
        return empty_res

    offset = (page - 1) * page_size
    excerpt_expr = func.coalesce(
        Article.lead_excerpt,
        func.substr(Article.clean_content, 1, 280),
    ).label("effective_excerpt")

    rows = (
        await session.execute(
            select(
                Article.id,
                Article.title,
                excerpt_expr,
                Article.canonical_url,
                Source.name.label("source_name"),
                Article.lang,
                Article.published_at,
                Article.topic,
                Article.sentiment_label,
                Article.cluster_id,
            )
            .join(Source, Source.id == Article.source_id)
            .where(*conditions)
            .order_by(Article.published_at.desc(), Article.id.desc())
            .offset(offset)
            .limit(page_size)
        )
    ).all()

    items: list[ArticleFeedItem] = []
    for row in rows:
        lang_code: LangCode = "vi" if str(row.lang) == "vi" else "en"
        raw_sent = str(row.sentiment_label)
        sent_label: SentimentLabel = (
            cast(SentimentLabel, raw_sent) if raw_sent in _VALID_SENTIMENTS else "neutral"
        )
        raw_excerpt = str(row.effective_excerpt).strip() if row.effective_excerpt else None
        items.append(
            ArticleFeedItem(
                id=row.id,
                title=str(row.title),
                lead_excerpt=raw_excerpt or None,
                canonical_url=str(row.canonical_url),
                source_name=str(row.source_name),
                lang=lang_code,
                published_at=_utc_iso(row.published_at),
                topic=str(row.topic),
                sentiment_label=sent_label,
                cluster_id=row.cluster_id,
            )
        )

    result = ArticleListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        has_next=(offset + len(items)) < total,
    )
    if use_cache:
        get_read_cache().set(cache_key, result, ttl_sec=READ_CACHE_TTL_SEC)
    return result
