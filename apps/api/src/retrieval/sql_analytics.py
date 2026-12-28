import math
import time
import unicodedata
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import cast

from sqlalchemy import ColumnElement, case, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import Settings, get_settings
from src.core.retention import compute_retention_cutoff, ensure_utc, get_utc_now
from src.db.models import Article, ArticleEntity, Entity, EventCluster
from src.nlp.canonicalizer import EntityCanonicalizer
from src.nlp.schemas import SentimentLabel
from src.retrieval.schemas import (
    ClusterSpotlight,
    DailyVolumeBucket,
    HotEntityStat,
    LangCode,
    LangSentimentBreakdown,
    TrendAnalyticsReport,
    TrendQueryInput,
)


def _pct(part: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return round((float(part) / float(total)) * 100.0, 2)


def _dominant_sentiment(pos: int, neu: int, neg: int) -> SentimentLabel:
    # Prefer directional sentiment only when strictly greater than both other classes
    if pos > neg and pos > neu:
        return "positive"
    if neg > pos and neg > neu:
        return "negative"
    return "neutral"


def _format_utc_iso(dt: datetime) -> str:
    aware = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return aware.strftime("%Y-%m-%dT%H:%M:%SZ")


class TrendAnalyticsService:
    """100% parameterized SQLAlchemy 2.0 async analytics comparing VI vs EN coverage & sentiment."""

    def __init__(
        self,
        settings: Settings | None = None,
        canonicalizer: EntityCanonicalizer | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.canonicalizer = canonicalizer or EntityCanonicalizer()

    async def analyze_trends(
        self,
        session: AsyncSession,
        query: TrendQueryInput | None = None,
        *,
        reference_time: datetime | None = None,
    ) -> TrendAnalyticsReport:
        """Execute parameterized PostgreSQL/SQLite aggregations and build a Vietnamese summary."""
        t_start = time.perf_counter()
        q = query or TrendQueryInput()
        max_days = min(
            self.settings.analytics_max_days_back,
            self.settings.news_retention_days,
        )
        now_utc = ensure_utc(reference_time) if reference_time is not None else get_utc_now()
        retention_cutoff = compute_retention_cutoff(now_utc, settings=self.settings)
        eff_hours: int | None = None
        if q.hours_back is not None:
            eff_hours = max(1, min(q.hours_back, max_days * 24))
            window_days = max(1, math.ceil(eff_hours / 24.0))
            cutoff_dt = max(retention_cutoff, now_utc - timedelta(hours=eff_hours))
        else:
            window_days = max(1, min(q.days_back, max_days))
            cutoff_dt = max(retention_cutoff, now_utc - timedelta(days=window_days))

        resolved_keys = self.canonicalizer.resolve_filter_keys(q.entity_names)
        raw_lower_names = [
            unicodedata.normalize("NFC", raw).strip().lower()
            for raw in q.entity_names
            if raw and raw.strip()
        ]

        conditions: list[ColumnElement[bool]] = [Article.published_at >= cutoff_dt]

        if q.topics:
            conditions.append(Article.topic.in_(list(dict.fromkeys(q.topics))))

        if q.sentiment_filter is not None:
            conditions.append(Article.sentiment_label == q.sentiment_filter)

        if q.entity_names:
            entity_predicates: list[ColumnElement[bool]] = []
            if resolved_keys:
                entity_predicates.append(Entity.normalized_key.in_(resolved_keys))
            if raw_lower_names:
                entity_predicates.append(func.lower(Entity.canonical_name).in_(raw_lower_names))

            if entity_predicates:
                matching_article_ids = (
                    select(ArticleEntity.article_id)
                    .join(Entity, Entity.id == ArticleEntity.entity_id)
                    .where(or_(*entity_predicates))
                )
                conditions.append(Article.id.in_(matching_article_ids))

        # 1. VI vs EN Sentiment Breakdown (single pass, zero join multiplication)
        pos_case = case((Article.sentiment_label == "positive", 1), else_=0)
        neu_case = case((Article.sentiment_label == "neutral", 1), else_=0)
        neg_case = case((Article.sentiment_label == "negative", 1), else_=0)

        lang_stmt = (
            select(
                Article.lang,
                func.count(Article.id).label("total"),
                func.coalesce(func.sum(pos_case), 0).label("pos"),
                func.coalesce(func.sum(neu_case), 0).label("neu"),
                func.coalesce(func.sum(neg_case), 0).label("neg"),
            )
            .where(*conditions)
            .group_by(Article.lang)
        )
        lang_rows = (await session.execute(lang_stmt)).all()

        breakdowns: dict[LangCode, LangSentimentBreakdown] = {
            "vi": LangSentimentBreakdown(lang="vi"),
            "en": LangSentimentBreakdown(lang="en"),
        }
        for row in lang_rows:
            lang_key = str(row.lang).lower()
            if lang_key not in ("vi", "en"):
                continue
            typed_lang = cast(LangCode, lang_key)
            tot = int(row.total or 0)
            pos = int(row.pos or 0)
            neu = int(row.neu or 0)
            neg = int(row.neg or 0)
            breakdowns[typed_lang] = LangSentimentBreakdown(
                lang=typed_lang,
                total_articles=tot,
                positive_count=pos,
                neutral_count=neu,
                negative_count=neg,
                positive_pct=_pct(pos, tot),
                neutral_pct=_pct(neu, tot),
                negative_pct=_pct(neg, tot),
            )

        vi_b = breakdowns["vi"]
        en_b = breakdowns["en"]
        total_articles = vi_b.total_articles + en_b.total_articles

        if vi_b.total_articles > 0 and en_b.total_articles > 0:
            vi_net = vi_b.positive_pct - vi_b.negative_pct
            en_net = en_b.positive_pct - en_b.negative_pct
            divergence_pct = round(abs(vi_net - en_net), 2)
        else:
            divergence_pct = 0.0

        # 2. Daily UTC Volume & Sentiment Time-Series (cross-dialect PostgreSQL + SQLite)
        conn = await session.connection()
        dialect_name = conn.dialect.name
        if dialect_name == "sqlite":
            day_expr = func.strftime("%Y-%m-%d", Article.published_at)
        else:
            day_expr = func.date(func.timezone("UTC", Article.published_at))

        vi_case = case((Article.lang == "vi", 1), else_=0)
        en_case = case((Article.lang == "en", 1), else_=0)

        daily_stmt = (
            select(
                day_expr.label("day_utc"),
                func.count(Article.id).label("total"),
                func.coalesce(func.sum(vi_case), 0).label("vi_cnt"),
                func.coalesce(func.sum(en_case), 0).label("en_cnt"),
                func.coalesce(func.sum(pos_case), 0).label("pos"),
                func.coalesce(func.sum(neu_case), 0).label("neu"),
                func.coalesce(func.sum(neg_case), 0).label("neg"),
            )
            .where(*conditions)
            .group_by(day_expr)
            .order_by(day_expr.asc())
        )
        daily_rows = (await session.execute(daily_stmt)).all()
        daily_series = [
            DailyVolumeBucket(
                date_utc=str(r.day_utc)[:10],
                total_articles=int(r.total or 0),
                vi_articles=int(r.vi_cnt or 0),
                en_articles=int(r.en_cnt or 0),
                positive_count=int(r.pos or 0),
                neutral_count=int(r.neu or 0),
                negative_count=int(r.neg or 0),
            )
            for r in daily_rows
            if r.day_utc is not None
        ]

        # 3. Top Hot Canonical Entities across filtered articles
        ent_stmt = (
            select(
                Entity.normalized_key,
                Entity.canonical_name,
                Entity.entity_type,
                func.count(func.distinct(Article.id)).label("art_cnt"),
                func.coalesce(func.sum(vi_case), 0).label("vi_cnt"),
                func.coalesce(func.sum(en_case), 0).label("en_cnt"),
                func.coalesce(func.sum(pos_case), 0).label("pos"),
                func.coalesce(func.sum(neu_case), 0).label("neu"),
                func.coalesce(func.sum(neg_case), 0).label("neg"),
            )
            .select_from(ArticleEntity)
            .join(Article, Article.id == ArticleEntity.article_id)
            .join(Entity, Entity.id == ArticleEntity.entity_id)
            .where(*conditions)
            .group_by(Entity.id, Entity.normalized_key, Entity.canonical_name, Entity.entity_type)
            .order_by(
                func.count(func.distinct(Article.id)).desc(),
                Entity.normalized_key.asc(),
            )
            .limit(q.top_entities_limit)
        )
        ent_rows = (await session.execute(ent_stmt)).all()
        top_entities = [
            HotEntityStat(
                normalized_key=str(r.normalized_key),
                canonical_name=str(r.canonical_name),
                entity_type=str(r.entity_type),
                article_count=int(r.art_cnt or 0),
                vi_count=int(r.vi_cnt or 0),
                en_count=int(r.en_cnt or 0),
                dominant_sentiment=_dominant_sentiment(
                    int(r.pos or 0), int(r.neu or 0), int(r.neg or 0)
                ),
            )
            for r in ent_rows
        ]

        # 4. Top EventClusters matching the active filter set (counts computed from valid rows)
        cluster_agg_subq = (
            select(
                Article.cluster_id.label("cluster_id"),
                func.coalesce(func.sum(vi_case), 0).label("vi_cnt"),
                func.coalesce(func.sum(en_case), 0).label("en_cnt"),
                func.max(Article.published_at).label("max_pub"),
            )
            .where(*conditions, Article.cluster_id.is_not(None))
            .group_by(Article.cluster_id)
            .subquery()
        )
        cluster_stmt = (
            select(
                EventCluster,
                cluster_agg_subq.c.vi_cnt,
                cluster_agg_subq.c.en_cnt,
                cluster_agg_subq.c.max_pub,
            )
            .join(cluster_agg_subq, cluster_agg_subq.c.cluster_id == EventCluster.id)
            .order_by(
                (cluster_agg_subq.c.vi_cnt + cluster_agg_subq.c.en_cnt).desc(),
                cluster_agg_subq.c.max_pub.desc(),
            )
            .limit(q.top_clusters_limit)
        )
        cluster_rows = (await session.execute(cluster_stmt)).all()
        top_clusters = [
            ClusterSpotlight(
                cluster_id=str(r.EventCluster.id),
                canonical_title_vi=r.EventCluster.canonical_title_vi,
                primary_topic=r.EventCluster.primary_topic,
                vi_article_count=int(r.vi_cnt or 0),
                en_article_count=int(r.en_cnt or 0),
                total_articles=int(r.vi_cnt or 0) + int(r.en_cnt or 0),
                last_updated_at=_format_utc_iso(
                    r.max_pub if isinstance(r.max_pub, datetime) else r.EventCluster.last_updated_at
                ),
            )
            for r in cluster_rows
        ]

        duration_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        summary_vi = self._render_summary_markdown_vi(
            window_days=window_days,
            window_hours=eff_hours,
            topics=q.topics,
            resolved_keys=resolved_keys,
            total_articles=total_articles,
            vi_b=vi_b,
            en_b=en_b,
            divergence_pct=divergence_pct,
            daily_series=daily_series,
            top_entities=top_entities,
            top_clusters=top_clusters,
        )

        return TrendAnalyticsReport(
            window_days=window_days,
            cutoff_utc=_format_utc_iso(cutoff_dt),
            reference_utc=_format_utc_iso(now_utc),
            resolved_entity_keys=resolved_keys,
            total_articles=total_articles,
            vi_breakdown=vi_b,
            en_breakdown=en_b,
            sentiment_divergence_pct=divergence_pct,
            daily_series=daily_series,
            top_entities=top_entities,
            top_clusters=top_clusters,
            duration_ms=duration_ms,
            summary_markdown_vi=summary_vi,
        )

    @staticmethod
    def _render_summary_markdown_vi(
        *,
        window_days: int,
        window_hours: int | None = None,
        topics: Sequence[str],
        resolved_keys: list[str],
        total_articles: int,
        vi_b: LangSentimentBreakdown,
        en_b: LangSentimentBreakdown,
        divergence_pct: float,
        daily_series: list[DailyVolumeBucket],
        top_entities: list[HotEntityStat],
        top_clusters: list[ClusterSpotlight],
    ) -> str:
        """Render a concise, factual Vietnamese statistical digest for LLM synthesis."""
        scope_parts: list[str] = [
            f"{window_hours} giờ gần nhất"
            if window_hours is not None
            else f"{window_days} ngày gần nhất"
        ]
        if topics:
            scope_parts.append(f"chủ đề={','.join(topics)}")
        if resolved_keys:
            scope_parts.append(f"thực thể={','.join(resolved_keys)}")
        scope_str = " | ".join(scope_parts)

        if total_articles == 0:
            return (
                f"[Thống kê SQL ({scope_str})]: Không ghi nhận bài báo nào khớp bộ lọc "
                "trong cơ sở dữ liệu hiện tại."
            )

        lines: list[str] = [
            f"### Thống kê định lượng từ PostgreSQL ({scope_str})",
            f"- **Tổng lượng tin ghi nhận:** {total_articles} bài báo "
            f"(Báo Tiếng Việt: {vi_b.total_articles} bài; "
            f"Báo Quốc tế EN: {en_b.total_articles} bài).",
        ]

        if vi_b.total_articles > 0:
            lines.append(
                f"- **Sắc thái Báo Tiếng Việt (VI):** Tích cực {vi_b.positive_pct:.1f}% "
                f"({vi_b.positive_count}), Trung lập {vi_b.neutral_pct:.1f}% "
                f"({vi_b.neutral_count}), Tiêu cực {vi_b.negative_pct:.1f}% "
                f"({vi_b.negative_count})."
            )
        if en_b.total_articles > 0:
            lines.append(
                f"- **Sắc thái Báo Quốc tế (EN):** Tích cực {en_b.positive_pct:.1f}% "
                f"({en_b.positive_count}), Trung lập {en_b.neutral_pct:.1f}% "
                f"({en_b.neutral_count}), Tiêu cực {en_b.negative_pct:.1f}% "
                f"({en_b.negative_count})."
            )
        if vi_b.total_articles > 0 and en_b.total_articles > 0:
            lines.append(
                "- **Độ lệch cán cân cảm xúc ròng (VI vs EN):** "
                f"{divergence_pct:.2f} điểm phần trăm."
            )

        if daily_series:
            peak_day = max(daily_series, key=lambda d: (d.total_articles, d.date_utc))
            lines.append(
                f"- **Ngày cao điểm đưa tin (UTC):** {peak_day.date_utc} với "
                f"{peak_day.total_articles} bài (VI: {peak_day.vi_articles}, "
                f"EN: {peak_day.en_articles})."
            )

        if top_entities:
            ent_snippets = [
                f"{e.canonical_name} ({e.article_count} bài: {e.vi_count} VI / {e.en_count} EN)"
                for e in top_entities[:5]
            ]
            lines.append(f"- **Thực thể nổi bật:** {'; '.join(ent_snippets)}.")

        if top_clusters:
            cl_snippets = [
                f'"{c.canonical_title_vi}" ({c.vi_article_count} VI + {c.en_article_count} EN)'
                for c in top_clusters[:3]
            ]
            lines.append(f"- **Cụm sự kiện tiêu điểm:** {'; '.join(cl_snippets)}.")

        return "\n".join(lines)


# Alias matching spec terminology
TrendAnalyticsTool = TrendAnalyticsService
