from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from src.nlp.schemas import SentimentLabel

SearchScopeDays = Literal[7, 14, 30]
RetrievalMode = Literal["naive_dense", "bilingual_hybrid_rrf", "full_hybrid_rerank"]
TopicSlug = Literal["tech_ai", "finance_macro", "business", "world"]
LangCode = Literal["vi", "en"]
QueryIntent = Literal["news_qa", "cross_source_comparison", "trend_analytics", "out_of_scope"]


class SearchFilters(BaseModel):
    """Structured search filter contract shared by QueryPlanner, Qdrant, and REST endpoints."""

    time_window_hours: int | None = Field(
        default=168,
        ge=1,
        le=8760,
        description="Lookback window in hours (default 7 days); None disables time cutoff.",
    )
    topics: list[TopicSlug] = Field(default_factory=list)
    entities_normalized: list[str] = Field(default_factory=list)
    sentiment_filter: SentimentLabel | None = None
    cluster_id: UUID | None = None
    langs: list[LangCode] = Field(default_factory=list)


class QueryPlan(BaseModel):
    """Bilingual query expansion and intent classification emitted by Node 1."""

    intent: QueryIntent
    query_vi: str = Field(min_length=1, description="Optimized Vietnamese search query.")
    query_en: str = Field(
        default="",
        description="Translated/expanded international English search query.",
    )
    filters: SearchFilters = Field(default_factory=SearchFilters)
    needs_sql_stats: bool = False


class RetrievedSource(BaseModel):
    """A reranked, deduplicated news chunk assigned a 1-based inline citation ID."""

    citation_id: int = Field(ge=1)
    article_id: str
    cluster_id: str | None = None
    chunk_index: int = Field(default=0, ge=0)
    lang: LangCode
    source_slug: str = "unknown"
    source_name: str
    title: str
    url: str
    published_at: str
    topic: str = "world"
    sentiment_label: SentimentLabel = "neutral"
    rerank_score: float
    rrf_score: float = 0.0
    excerpt: str
    origin: Literal["local_qdrant", "web_fallback"] = "local_qdrant"


class RetrievalTelemetry(BaseModel):
    """Waterfall latency and candidate funnel telemetry for Agent SSE & Arena evaluation."""

    mode: RetrievalMode
    filter_applied_strictly: bool = True
    resolved_entity_keys: list[str] = Field(default_factory=list)
    vi_branch_hits: int = 0
    en_branch_hits: int = 0
    fused_candidates: int = 0
    vi_candidates: int = 0
    en_candidates: int = 0
    selected_count: int = 0
    vi_selected: int = 0
    en_selected: int = 0
    embed_ms: float = 0.0
    qdrant_rrf_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0


class HybridRetrievalResult(BaseModel):
    """Complete output of HybridNewsRetriever ready for LangGraph Node 2 & Node 5."""

    sources: list[RetrievedSource]
    untrusted_context_xml: str
    telemetry: RetrievalTelemetry


class TrendQueryInput(BaseModel):
    """Validated, injection-safe input parameters for PostgreSQL trend & sentiment analytics."""

    days_back: int = Field(default=7, ge=1, le=30)
    hours_back: int | None = Field(
        default=None,
        ge=1,
        le=720,
        description="Optional exact hour lookback overriding days_back (e.g. 6h Pulse filter).",
    )
    topics: list[TopicSlug] = Field(default_factory=list)
    entity_names: list[str] = Field(default_factory=list)
    sentiment_filter: SentimentLabel | None = None
    top_entities_limit: int = Field(default=10, ge=1, le=30)
    top_clusters_limit: int = Field(default=5, ge=1, le=20)


class LangSentimentBreakdown(BaseModel):
    """Article volume and 3-class sentiment share for a single language stream (VI or EN)."""

    lang: LangCode
    total_articles: int = 0
    positive_count: int = 0
    neutral_count: int = 0
    negative_count: int = 0
    positive_pct: float = 0.0
    neutral_pct: float = 0.0
    negative_pct: float = 0.0


class DailyVolumeBucket(BaseModel):
    """UTC calendar day aggregation of bilingual volume and sentiment."""

    date_utc: str
    total_articles: int = 0
    vi_articles: int = 0
    en_articles: int = 0
    positive_count: int = 0
    neutral_count: int = 0
    negative_count: int = 0


class HotEntityStat(BaseModel):
    """Most frequently mentioned canonical entity within the queried window."""

    normalized_key: str
    canonical_name: str
    entity_type: str
    article_count: int
    vi_count: int
    en_count: int
    dominant_sentiment: SentimentLabel


class ClusterSpotlight(BaseModel):
    """Top cross-lingual EventCluster matching the queried window and filters."""

    cluster_id: str
    canonical_title_vi: str
    primary_topic: str
    vi_article_count: int
    en_article_count: int
    total_articles: int
    last_updated_at: str


class TrendAnalyticsReport(BaseModel):
    """Structured SQL analytics output serving both LangGraph SQLTrendNode and Pulse UI."""

    window_days: int
    cutoff_utc: str
    reference_utc: str
    resolved_entity_keys: list[str] = Field(default_factory=list)
    total_articles: int = 0
    vi_breakdown: LangSentimentBreakdown
    en_breakdown: LangSentimentBreakdown
    sentiment_divergence_pct: float = 0.0
    daily_series: list[DailyVolumeBucket] = Field(default_factory=list)
    top_entities: list[HotEntityStat] = Field(default_factory=list)
    top_clusters: list[ClusterSpotlight] = Field(default_factory=list)
    duration_ms: float = 0.0
    summary_markdown_vi: str
