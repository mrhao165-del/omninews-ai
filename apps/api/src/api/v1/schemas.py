from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, TypeAdapter, field_validator

from src.agent.state import ValidationReport
from src.nlp.schemas import SentimentLabel
from src.retrieval.schemas import (
    ClusterSpotlight,
    DailyVolumeBucket,
    HotEntityStat,
    LangCode,
    LangSentimentBreakdown,
    QueryPlan,
    RetrievalMode,
    RetrievalTelemetry,
    RetrievedSource,
    SearchScopeDays,
)


class ChatStreamRequest(BaseModel):
    """Validated payload for POST /api/v1/chat/stream."""

    search_scope_days: SearchScopeDays = 7
    question: str = Field(min_length=1, max_length=1200)
    thread_id: str | None = Field(default=None, max_length=128)
    retrieval_mode: RetrievalMode = "full_hybrid_rerank"
    enable_corrective_loop: bool = True
    cluster_id: UUID | None = None

    @field_validator("question")
    @classmethod
    def _strip_non_empty_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned

    @field_validator("thread_id")
    @classmethod
    def _normalize_thread_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class AgentStepEvent(BaseModel):
    """SSE event emitted when an OmniNewsGraph node starts or finishes."""

    type: Literal["agent_step"] = "agent_step"
    node: str
    status: Literal["started", "completed"]
    duration_ms: float = 0.0
    detail: dict[str, object] = Field(default_factory=dict)


class SourcesSelectedEvent(BaseModel):
    """SSE event carrying deduplicated, reranked citation sources."""

    type: Literal["sources_selected"] = "sources_selected"
    sources: list[RetrievedSource]


class TokenDeltaEvent(BaseModel):
    """SSE event carrying incremental Vietnamese synthesis tokens."""

    type: Literal["token_delta"] = "token_delta"
    delta: str


class VerificationReportEvent(BaseModel):
    """SSE event carrying deterministic CitationAndLanguageValidator telemetry."""

    type: Literal["verification_report"] = "verification_report"
    report: ValidationReport


class DoneEvent(BaseModel):
    """Terminal SSE event closing a chat turn with telemetry summary."""

    type: Literal["done"] = "done"
    thread_id: str
    total_latency_ms: float
    ttft_ms: float
    loop_count: int = 0
    llm_provider_used: str = "none"
    verification_passed: bool = False
    final_answer_vi: str = ""
    step_timings_ms: dict[str, float] = Field(default_factory=dict)


class ErrorEvent(BaseModel):
    """Structured SSE error event when LLM failover cascade is exhausted or fails."""

    type: Literal["error"] = "error"
    code: str
    message: str


SSEEventPayload = Annotated[
    AgentStepEvent
    | SourcesSelectedEvent
    | TokenDeltaEvent
    | VerificationReportEvent
    | DoneEvent
    | ErrorEvent,
    Field(discriminator="type"),
]
SSE_EVENT_ADAPTER: TypeAdapter[SSEEventPayload] = TypeAdapter(SSEEventPayload)


class ThreadMessageItem(BaseModel):
    """Single message turn loaded from AsyncPostgresSaver / MemorySaver thread history."""

    role: Literal["user", "assistant"]
    content: str


class ThreadHistoryResponse(BaseModel):
    """Persisted multi-turn conversation state for GET /api/v1/chat/threads/{thread_id}."""

    thread_id: str
    messages: list[ThreadMessageItem] = Field(default_factory=list)
    last_sources: list[RetrievedSource] = Field(default_factory=list)
    last_verification_passed: bool | None = None


class EventEntityBadge(BaseModel):
    """Canonical entity badge displayed on EventCluster cards and deep-dive pages."""

    normalized_key: str
    canonical_name: str
    entity_type: str


class EventSourcePreview(BaseModel):
    """Distinct media outlet contributing to an EventCluster."""

    source_name: str
    lang: LangCode


class EventClusterSummary(BaseModel):
    """Feed card payload for GET /api/v1/events."""

    cluster_id: UUID
    canonical_title_vi: str
    summary_vi: str | None = None
    primary_topic: str
    first_seen_at: str
    last_updated_at: str
    vi_article_count: int
    en_article_count: int
    total_articles: int
    lang_coverage: Literal["bilingual", "vi_only", "en_only"]
    sentiment_pos_count: int
    sentiment_neu_count: int
    sentiment_neg_count: int
    sources: list[EventSourcePreview] = Field(default_factory=list)
    top_entities: list[EventEntityBadge] = Field(default_factory=list)


class EventListResponse(BaseModel):
    """Paginated response for GET /api/v1/events."""

    items: list[EventClusterSummary] = Field(default_factory=list)
    total: int
    page: int
    page_size: int
    has_next: bool


class ArticleFeedItem(BaseModel):
    """Individual article card payload for the 7-day rolling feed GET /api/v1/articles."""

    id: UUID
    title: str
    lead_excerpt: str | None = None
    canonical_url: str
    source_name: str
    lang: LangCode
    published_at: str
    topic: str
    sentiment_label: SentimentLabel
    cluster_id: UUID | None = None


class ArticleListResponse(BaseModel):
    """Paginated response for GET /api/v1/articles."""

    items: list[ArticleFeedItem] = Field(default_factory=list)
    total: int
    page: int
    page_size: int
    has_next: bool


class EventArticleItem(BaseModel):
    """Article timeline entry inside GET /api/v1/events/{cluster_id}."""

    article_id: UUID
    source_slug: str
    source_name: str
    lang: LangCode
    title: str
    url: str
    author: str | None = None
    published_at: str
    topic: str
    sentiment_label: SentimentLabel
    sentiment_score: float
    lead_excerpt: str | None = None
    entities: list[EventEntityBadge] = Field(default_factory=list)


class EventComparisonSummary(BaseModel):
    """Cross-lingual domestic vs international comparison metrics for a cluster."""

    vi_breakdown: LangSentimentBreakdown
    en_breakdown: LangSentimentBreakdown
    sentiment_divergence_pct: float
    earliest_lang: LangCode | None = None
    earliest_source: str | None = None
    lag_minutes_between_en_and_vi: float | None = None
    shared_entities: list[EventEntityBadge] = Field(default_factory=list)


class EventClusterDetailResponse(BaseModel):
    """Full deep-dive payload for GET /api/v1/events/{cluster_id}."""

    cluster: EventClusterSummary
    articles: list[EventArticleItem] = Field(default_factory=list)
    comparison: EventComparisonSummary


class HourlySentimentBucket(BaseModel):
    """Hourly UTC volume and sentiment aggregation for the Pulse Dashboard."""

    hour_utc: str
    total_articles: int = 0
    vi_articles: int = 0
    en_articles: int = 0
    positive_count: int = 0
    neutral_count: int = 0
    negative_count: int = 0


class PulseAnalyticsResponse(BaseModel):
    """Unified analytics dashboard payload for GET /api/v1/analytics/pulse."""

    window_hours: int
    window_days: int
    cutoff_utc: str
    reference_utc: str
    resolved_entity_keys: list[str] = Field(default_factory=list)
    total_articles: int = 0
    fastest_growing_topic: str | None = None
    vi_breakdown: LangSentimentBreakdown
    en_breakdown: LangSentimentBreakdown
    sentiment_divergence_pct: float = 0.0
    hourly_series: list[HourlySentimentBucket] = Field(default_factory=list)
    daily_series: list[DailyVolumeBucket] = Field(default_factory=list)
    top_entities: list[HotEntityStat] = Field(default_factory=list)
    top_clusters: list[ClusterSpotlight] = Field(default_factory=list)
    duration_ms: float = 0.0
    summary_markdown_vi: str = ""


class EvalCompareRequest(BaseModel):
    """Validated input for POST /api/v1/eval/compare."""

    question: str = Field(min_length=1, max_length=1200)
    reference_time: datetime | None = None

    @field_validator("question")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned


class EvalPipelineRun(BaseModel):
    """Single side of the Engineering Cockpit Naive vs Agentic RAG Arena."""

    pipeline: Literal["naive", "agentic"]
    retrieval_mode: RetrievalMode
    enable_corrective_loop: bool
    answer_vi: str
    sources: list[RetrievedSource] = Field(default_factory=list)
    query_plan: QueryPlan | None = None
    step_timings_ms: dict[str, float] = Field(default_factory=dict)
    retrieval_telemetry: RetrievalTelemetry | None = None
    synthesis_ttft_ms: float | None = None
    total_latency_ms: float
    loop_count: int = 0
    web_fallback_used: bool = False
    llm_provider_used: str = "none"
    validation_report: ValidationReport | None = None


class EvalCompareDelta(BaseModel):
    """Quantitative difference highlights between Agentic D and Naive A."""

    en_sources_delta: int
    total_sources_delta: int
    citation_rate_delta: float
    latency_delta_ms: float
    agentic_used_corrective_loop: bool


class EvalCompareResponse(BaseModel):
    """Side-by-side comparison payload for POST /api/v1/eval/compare."""

    question: str
    naive: EvalPipelineRun
    agentic: EvalPipelineRun
    delta_summary: EvalCompareDelta


class EvalBenchmarkConfigRow(BaseModel):
    """Summary metrics for one Ablation configuration (A, B, C, or D)."""

    config_id: Literal["A", "B", "C", "D"]
    label: str
    retrieval_mode: str
    enable_corrective_loop: bool
    samples_evaluated: int
    hit_rate_at_6: float
    mrr_at_10: float
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    refusal_accuracy: float
    vietnamese_compliance_rate: float
    valid_citation_rate: float
    composite_score: float
    p50_latency_ms: float
    p95_latency_ms: float


class EvalGate5Summary(BaseModel):
    """Automated GATE 5 pass/fail status from evals/reports/benchmark_results.json."""

    faithfulness_pass: bool
    answer_relevancy_pass: bool
    context_precision_pass: bool
    vietnamese_compliance_pass: bool
    valid_citation_pass: bool
    ablation_gain_pct: float
    ablation_gain_pass: bool
    overall_pass: bool


class EvalBenchmarkResponse(BaseModel):
    """Read-only Phase 5 RAGAS benchmark scorecard payload for GET /api/v1/eval/benchmark."""

    available: bool = False
    generated_at_utc: str | None = None
    total_samples: int = 0
    reference_time_iso: str | None = None
    judge_backend: str | None = None
    embeddings_backend: str | None = None
    configs: list[EvalBenchmarkConfigRow] = Field(default_factory=list)
    gate5: EvalGate5Summary | None = None
    security_redteam_total: int = 22
    security_redteam_blocked: int = 22


class AdminIngestRequest(BaseModel):
    """Optional configuration overrides for POST /api/v1/admin/ingest."""

    max_per_source: int = Field(default=15, ge=1, le=50)
    max_new_articles: int | None = Field(default=None, ge=1, le=50)
    respect_schedule: bool = True
    force: bool = False
