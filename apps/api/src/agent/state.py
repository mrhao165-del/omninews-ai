from datetime import UTC, datetime
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from src.retrieval.schemas import (
    QueryPlan,
    RetrievalMode,
    RetrievalTelemetry,
    RetrievedSource,
    SearchScopeDays,
)

GraderVerdict = Literal["sufficient", "insufficient_rewrite", "insufficient_web"]


class GraderDecision(BaseModel):
    """Structured relevance verdict emitted by RelevanceGraderNode."""

    verdict: GraderVerdict
    missing_aspect: str | None = Field(default=None)
    rewritten_query_vi: str | None = Field(default=None)
    rewritten_query_en: str | None = Field(default=None)
    relax_filters: bool = Field(default=False)


class ValidationReport(BaseModel):
    """Deterministic post-generation guardrail telemetry from CitationAndLanguageValidatorNode."""

    verification_passed: bool
    vietnamese_compliance_ok: bool
    vietnamese_diacritic_ratio: float
    valid_citations: list[int] = Field(default_factory=list)
    invalid_citations_removed: list[int] = Field(default_factory=list)
    valid_citation_rate: float = 1.0
    unauthorized_links_removed: int = 0
    prompt_leak_detected: bool = False
    warnings: list[str] = Field(default_factory=list)
    sanitized_answer_vi: str = ""


class OmniNewsGraphState(TypedDict, total=False):
    """Strongly typed LangGraph state shared across all 6 OmniNewsGraph nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    user_question: str
    query_plan: QueryPlan | None
    retrieved_sources: list[RetrievedSource]
    web_fallback_sources: list[RetrievedSource]
    sql_stats_summary: str | None
    grader_verdict: GraderVerdict
    grader_missing_aspect: str | None
    pending_rewrite_vi: str | None
    pending_rewrite_en: str | None
    pending_relax_filters: bool
    loop_count: int
    draft_answer_vi: str
    verification_passed: bool
    validation_report: ValidationReport | None
    step_timings_ms: dict[str, float]
    retrieval_telemetry: RetrievalTelemetry | None
    synthesis_ttft_ms: float | None
    llm_provider_used: str
    retrieval_mode: RetrievalMode
    search_scope_days: SearchScopeDays
    enable_corrective_loop: bool
    forced_cluster_id: str | None
    web_fallback_used: bool
    rewritten_queries: list[dict[str, str]]
    reference_time_iso: str | None


def build_turn_input(
    user_question: str,
    *,
    search_scope_days: SearchScopeDays = 7,
    retrieval_mode: RetrievalMode = "full_hybrid_rerank",
    enable_corrective_loop: bool = True,
    forced_cluster_id: str | None = None,
    reference_time: datetime | None = None,
) -> OmniNewsGraphState:
    """Build a fresh per-turn graph input preventing state bleed across checkpointed threads."""
    ref_iso: str | None = None
    if reference_time is not None:
        aware = (
            reference_time.replace(tzinfo=UTC)
            if reference_time.tzinfo is None
            else reference_time.astimezone(UTC)
        )
        ref_iso = aware.strftime("%Y-%m-%dT%H:%M:%SZ")

    clean_q = user_question.strip()
    return OmniNewsGraphState(
        messages=[HumanMessage(content=clean_q)],
        user_question=clean_q,
        query_plan=None,
        retrieved_sources=[],
        web_fallback_sources=[],
        sql_stats_summary=None,
        grader_verdict="sufficient",
        grader_missing_aspect=None,
        pending_rewrite_vi=None,
        pending_rewrite_en=None,
        pending_relax_filters=False,
        loop_count=0,
        draft_answer_vi="",
        verification_passed=False,
        validation_report=None,
        step_timings_ms={},
        retrieval_telemetry=None,
        synthesis_ttft_ms=None,
        llm_provider_used="none",
        search_scope_days=search_scope_days,
        retrieval_mode=retrieval_mode,
        enable_corrective_loop=enable_corrective_loop,
        forced_cluster_id=forced_cluster_id,
        web_fallback_used=False,
        rewritten_queries=[],
        reference_time_iso=ref_iso,
    )
