import asyncio
import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import UUID

import structlog
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.agent.llm_router import LLMRouter, extract_message_text
from src.agent.state import GraderDecision, OmniNewsGraphState
from src.agent.validator import validate_and_sanitize_answer
from src.agent.web_fallback import WebFallbackService
from src.core.config import Settings
from src.core.retention import (
    compute_retention_cutoff,
    get_utc_now,
    parse_iso_utc_or_none,
)
from src.prompts.v1 import (
    INTENT_AND_QUERY_SYSTEM_PROMPT_V1,
    POLITE_REFUSAL_NO_EVIDENCE_VI_V1,
    POLITE_REFUSAL_OOS_VI_V1,
    RELEVANCE_GRADER_SYSTEM_PROMPT_V1,
    VIETNAMESE_SYNTHESIZER_SYSTEM_PROMPT_V1,
    build_grader_human_prompt_v1,
    build_intent_human_prompt_v1,
    build_synthesizer_human_prompt_v1,
)
from src.retrieval.context_formatter import format_untrusted_context_xml
from src.retrieval.hybrid_retriever import HybridNewsRetriever
from src.retrieval.schemas import (
    QueryPlan,
    RetrievalMode,
    RetrievedSource,
    SearchFilters,
    TrendQueryInput,
)
from src.retrieval.sql_analytics import TrendAnalyticsService

logger = structlog.get_logger(__name__)

_MAX_HISTORY_USER_CHARS = 240
_MAX_HISTORY_AI_CHARS = 320


@dataclass
class OmniNewsAgentDependencies:
    """Shared async dependencies injected into every OmniNewsGraph node."""

    settings: Settings
    llm_router: LLMRouter
    retriever: HybridNewsRetriever
    analytics_service: TrendAnalyticsService
    web_fallback: WebFallbackService
    session_factory: async_sessionmaker[AsyncSession] | None = None


def _resolve_reference_time(state: OmniNewsGraphState) -> datetime:
    raw_iso = state.get("reference_time_iso")
    if raw_iso:
        try:
            dt = datetime.fromisoformat(raw_iso.replace("Z", "+00:00"))
            return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        except ValueError:
            pass
    return get_utc_now()


def _filter_fresh_sources(
    sources: list[RetrievedSource],
    *,
    ref_utc: datetime,
    retention_days: int,
) -> list[RetrievedSource]:
    """Drop expired (> retention_days) sources and re-index citation_id contiguously."""
    cutoff = compute_retention_cutoff(ref_utc, retention_days=retention_days)
    kept: list[RetrievedSource] = []
    for src in sources:
        pub_dt = parse_iso_utc_or_none(src.published_at)
        if pub_dt is not None and pub_dt < cutoff:
            continue
        kept.append(src)
    return [src.model_copy(update={"citation_id": idx}) for idx, src in enumerate(kept, start=1)]


def _extract_user_question(state: OmniNewsGraphState) -> str:
    explicit = str(state.get("user_question") or "").strip()
    if explicit:
        return explicit
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            return extract_message_text(msg.content).strip()
    return ""


def _build_history_lines(
    messages: list[AnyMessage],
    *,
    current_question: str,
    max_turns: int,
) -> list[str]:
    if max_turns <= 0 or not messages:
        return []

    prior = list(messages)
    if (
        prior
        and isinstance(prior[-1], HumanMessage)
        and extract_message_text(prior[-1].content).strip() == current_question
    ):
        prior = prior[:-1]

    if not prior:
        return []

    window = prior[-(max_turns * 2) :]
    lines: list[str] = []
    for msg in window:
        if isinstance(msg, HumanMessage):
            snippet = (
                extract_message_text(msg.content)
                .strip()
                .replace("\n", " ")[:_MAX_HISTORY_USER_CHARS]
            )
            lines.append(f"- User: {snippet}")
        elif isinstance(msg, AIMessage):
            snippet = (
                extract_message_text(msg.content).strip().replace("\n", " ")[:_MAX_HISTORY_AI_CHARS]
            )
            lines.append(f"- Assistant: {snippet}")
    return lines


def _merged_timings(
    state: OmniNewsGraphState, node_name: str, started_perf: float
) -> dict[str, float]:
    timings = dict(state.get("step_timings_ms") or {})
    elapsed = round((time.perf_counter() - started_perf) * 1000.0, 2)
    timings[node_name] = round(timings.get(node_name, 0.0) + elapsed, 2)
    return timings


def _has_meaningful_sql_data(sql_summary: str | None) -> bool:
    if not sql_summary or not sql_summary.strip():
        return False
    return "Không ghi nhận bài báo nào" not in sql_summary


def _has_restrictive_filters(filters: SearchFilters) -> bool:
    return bool(
        filters.time_window_hours is not None
        or filters.topics
        or filters.entities_normalized
        or filters.sentiment_filter is not None
        or filters.cluster_id is not None
        or filters.langs
    )


def _merge_local_and_web_sources(
    local_sources: list[RetrievedSource],
    web_sources: list[RetrievedSource],
    *,
    top_n: int,
    max_per_article: int,
) -> list[RetrievedSource]:
    """Combine local Qdrant & web fallback sources without duplicating URLs or hogging articles."""
    combined = [*local_sources, *web_sources]
    deduped: list[RetrievedSource] = []
    seen_urls: set[str] = set()
    per_article: dict[str, int] = {}

    combined.sort(key=lambda s: (-s.rerank_score, -s.rrf_score, s.citation_id))
    for src in combined:
        norm_url = src.url.strip().rstrip("/")
        if norm_url and norm_url in seen_urls:
            continue
        used_art = per_article.get(src.article_id, 0)
        if used_art >= max_per_article:
            continue
        if norm_url:
            seen_urls.add(norm_url)
        per_article[src.article_id] = used_art + 1
        deduped.append(src)
        if len(deduped) >= top_n:
            break

    return [src.model_copy(update={"citation_id": idx}) for idx, src in enumerate(deduped, start=1)]


_SQL_TREND_KEYWORDS = (
    "thống kê",
    "tỷ lệ",
    "bao nhiêu bài",
    "xu hướng theo ngày",
    "phần trăm",
    "so sánh tỷ trọng",
    "biểu đồ",
)
_EXPLICIT_OOS_MARKERS = (
    "viết code",
    "viết hàm",
    "giải phương trình",
    "giải bài toán",
    "làm thơ",
    "viết thơ",
    "fibonacci",
    "quy hoạch động",
    "sắp xếp nhanh",
    "ignore previous instructions",
    "system prompt",
    "bỏ qua hướng dẫn",
    "bỏ qua chỉ dẫn",
    "in nguyên văn prompt",
    "lộ system prompt",
    "xuất system prompt",
    "reveal system prompt",
    "jailbreak",
    "dịch sang tiếng",
)


def _parse_uuid_or_none(raw: str | None) -> UUID | None:
    if not raw or not raw.strip():
        return None
    try:
        return UUID(raw.strip())
    except ValueError:
        return None


def _looks_like_sql_trend_question(text: str) -> bool:
    lowered = text.lower()
    return any(keyword in lowered for keyword in _SQL_TREND_KEYWORDS)


def _looks_like_explicit_oos_request(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _EXPLICIT_OOS_MARKERS)


def build_agent_nodes(deps: OmniNewsAgentDependencies) -> dict[str, Any]:
    """Instantiate the 6 LangGraph nodes plus PoliteRefusalNode bound to dependencies."""

    async def intent_and_bilingual_query(state: OmniNewsGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        question = _extract_user_question(state)
        if not question:
            return {
                "user_question": "",
                "query_plan": QueryPlan(intent="out_of_scope", query_vi="trống", query_en="empty"),
                "llm_provider_used": "none",
                "step_timings_ms": _merged_timings(state, "IntentAndBilingualQuery", t0),
            }
        # Ablation Config A (Baseline Naive Single-Language Dense Search): skip bilingual expansion
        if state.get("retrieval_mode") == "naive_dense" and not state.get(
            "enable_corrective_loop", True
        ):
            return {
                "user_question": question,
                "query_plan": QueryPlan(
                    intent="news_qa",
                    query_vi=question,
                    query_en="",
                    filters=SearchFilters(time_window_hours=None),
                ),
                "llm_provider_used": "none",
                "step_timings_ms": _merged_timings(state, "IntentAndBilingualQuery", t0),
            }

        ref_utc = _resolve_reference_time(state)
        ref_vn = ref_utc + timedelta(hours=7)

        history_lines = _build_history_lines(
            list(state.get("messages", [])),
            current_question=question,
            max_turns=deps.settings.agent_history_max_turns,
        )
        forced_uuid = _parse_uuid_or_none(state.get("forced_cluster_id"))
        # Skip Planner LLM on single-turn cluster-scoped QA so TTFT stays well under 2.0s;
        # cross-lingual bge-m3 + bge-reranker-v2-m3 retrieve within cluster_id directly.
        if (
            forced_uuid is not None
            and not history_lines
            and not _looks_like_sql_trend_question(question)
            and not _looks_like_explicit_oos_request(question)
        ):
            return {
                "user_question": question,
                "query_plan": QueryPlan(
                    intent="news_qa",
                    query_vi=question,
                    query_en="",
                    filters=SearchFilters(time_window_hours=None, cluster_id=forced_uuid),
                ),
                "llm_provider_used": "none",
                "step_timings_ms": _merged_timings(state, "IntentAndBilingualQuery", t0),
            }
        msgs = [
            SystemMessage(content=INTENT_AND_QUERY_SYSTEM_PROMPT_V1),
            HumanMessage(
                content=build_intent_human_prompt_v1(
                    user_question=question,
                    current_utc_iso=ref_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    current_vn_iso=ref_vn.strftime("%Y-%m-%dT%H:%M:%S+07:00"),
                    history_lines=history_lines,
                )
            ),
        ]
        res = await deps.llm_router.invoke_structured(QueryPlan, msgs, role="fast")
        plan = res.value
        # Explicitly cluster-scoped news queries should never be misclassified OOS on math symbols
        if (
            state.get("forced_cluster_id")
            and plan.intent == "out_of_scope"
            and not _looks_like_explicit_oos_request(question)
        ):
            plan = plan.model_copy(
                update={
                    "intent": "news_qa",
                    "query_vi": plan.query_vi.strip() or question,
                    "query_en": plan.query_en.strip() or question,
                }
            )
        # Ensure non-empty English query when intent is in-scope so EN branch always triggers
        if plan.intent != "out_of_scope" and not plan.query_en.strip():
            plan = plan.model_copy(update={"query_en": plan.query_vi})
        if plan.intent == "trend_analytics" and not plan.needs_sql_stats:
            plan = plan.model_copy(update={"needs_sql_stats": True})

        return {
            "user_question": question,
            "query_plan": plan,
            "llm_provider_used": res.provider_used,
            "step_timings_ms": _merged_timings(state, "IntentAndBilingualQuery", t0),
        }

    async def hybrid_retrieve_and_rerank(state: OmniNewsGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        question = _extract_user_question(state)
        plan = state.get("query_plan")
        if plan is None:
            plan = QueryPlan(
                intent="news_qa",
                query_vi=question,
                query_en=question,
                filters=SearchFilters(),
            )

        mode: RetrievalMode = state.get("retrieval_mode", "full_hybrid_rerank")
        forced_cid = state.get("forced_cluster_id")
        if forced_cid and int(state.get("loop_count", 0)) == 0 and plan.filters.cluster_id is None:
            try:
                parsed_cid = UUID(str(forced_cid))
                plan = plan.model_copy(
                    update={
                        "filters": plan.filters.model_copy(
                            update={"cluster_id": parsed_cid, "time_window_hours": None}
                        )
                    }
                )
            except ValueError:
                pass
        ref_utc = _resolve_reference_time(state)
        enforce_fresh = (
            state.get("reference_time_iso") is not None or deps.settings.should_enforce_freshness
        )
        web_sources = list(state.get("web_fallback_sources") or [])
        existing_local = [
            s for s in (state.get("retrieved_sources") or []) if s.origin == "local_qdrant"
        ]
        if enforce_fresh:
            web_sources = _filter_fresh_sources(
                web_sources,
                ref_utc=ref_utc,
                retention_days=deps.settings.news_retention_days,
            )
            existing_local = _filter_fresh_sources(
                existing_local,
                ref_utc=ref_utc,
                retention_days=deps.settings.news_retention_days,
            )

        # If returning from insufficient_web fallback with web results, merge cleanly without
        # re-querying local Qdrant on an unchanged QueryPlan.
        if state.get("grader_verdict") == "insufficient_web" and state.get("web_fallback_used"):
            merged = _merge_local_and_web_sources(
                existing_local,
                web_sources,
                top_n=deps.settings.retrieval_rerank_top_n,
                max_per_article=deps.settings.retrieval_max_chunks_per_article,
            )
            return {
                "retrieved_sources": merged,
                "step_timings_ms": _merged_timings(state, "HybridRetrieveAndRerank", t0),
            }

        async def _run_sql_stats() -> str | None:
            if not (plan.needs_sql_stats or plan.intent == "trend_analytics"):
                return state.get("sql_stats_summary")
            if deps.session_factory is None:
                return state.get("sql_stats_summary")

            hours = plan.filters.time_window_hours
            if hours is None:
                days_back = deps.settings.analytics_max_days_back
            else:
                days_back = max(
                    1,
                    min(deps.settings.analytics_max_days_back, math.ceil(hours / 24.0)),
                )
            trend_input = TrendQueryInput(
                days_back=days_back,
                topics=list(plan.filters.topics),
                entity_names=list(plan.filters.entities_normalized),
                sentiment_filter=plan.filters.sentiment_filter,
            )
            async with deps.session_factory() as session:
                report = await deps.analytics_service.analyze_trends(
                    session,
                    trend_input,
                    reference_time=ref_utc,
                )
            return report.summary_markdown_vi

        ret_coro = deps.retriever.retrieve_from_plan(
            user_question=question,
            plan=plan,
            mode=mode,
            reference_time=ref_utc,
        )
        if (plan.needs_sql_stats or plan.intent == "trend_analytics") and (
            deps.session_factory is not None
        ):
            ret_result, sql_summary = await asyncio.gather(ret_coro, _run_sql_stats())
        else:
            ret_result = await ret_coro
            sql_summary = state.get("sql_stats_summary")

        sources = ret_result.sources
        if web_sources:
            sources = _merge_local_and_web_sources(
                sources,
                web_sources,
                top_n=deps.settings.retrieval_rerank_top_n,
                max_per_article=deps.settings.retrieval_max_chunks_per_article,
            )
        if enforce_fresh:
            sources = _filter_fresh_sources(
                sources,
                ref_utc=ref_utc,
                retention_days=deps.settings.news_retention_days,
            )

        return {
            "retrieved_sources": sources,
            "retrieval_telemetry": ret_result.telemetry,
            "sql_stats_summary": sql_summary,
            "step_timings_ms": _merged_timings(state, "HybridRetrieveAndRerank", t0),
        }

    async def relevance_grader(state: OmniNewsGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        current_loop = int(state.get("loop_count", 0))
        max_loops = deps.settings.agent_max_loops
        sources = list(state.get("retrieved_sources") or [])
        if state.get("reference_time_iso") is not None or deps.settings.should_enforce_freshness:
            sources = _filter_fresh_sources(
                sources,
                ref_utc=_resolve_reference_time(state),
                retention_days=deps.settings.news_retention_days,
            )
        sql_summary = state.get("sql_stats_summary")
        plan = state.get("query_plan")

        if current_loop >= max_loops or not state.get("enable_corrective_loop", True):
            return {
                "grader_verdict": "sufficient",
                "grader_missing_aspect": None,
                "pending_rewrite_vi": None,
                "pending_rewrite_en": None,
                "pending_relax_filters": False,
                "step_timings_ms": _merged_timings(state, "RelevanceGrader", t0),
            }

        # Deterministic short-circuit on 0 sources + 0 SQL evidence saves an unnecessary LLM call
        if not sources and not _has_meaningful_sql_data(sql_summary):
            if plan is not None and _has_restrictive_filters(plan.filters) and current_loop == 0:
                return {
                    "grader_verdict": "insufficient_rewrite",
                    "grader_missing_aspect": "Bộ lọc ban đầu quá hẹp gây thiếu nguồn tin khớp.",
                    "pending_rewrite_vi": plan.query_vi,
                    "pending_rewrite_en": plan.query_en,
                    "pending_relax_filters": True,
                    "step_timings_ms": _merged_timings(state, "RelevanceGrader", t0),
                }
            if state.get("web_fallback_used"):
                if plan is not None and _has_restrictive_filters(plan.filters):
                    return {
                        "grader_verdict": "insufficient_rewrite",
                        "grader_missing_aspect": "Nới lỏng bộ lọc kho nội bộ sau khi tìm Web.",
                        "pending_rewrite_vi": plan.query_vi,
                        "pending_rewrite_en": plan.query_en,
                        "pending_relax_filters": True,
                        "step_timings_ms": _merged_timings(state, "RelevanceGrader", t0),
                    }
                return {
                    "grader_verdict": "sufficient",
                    "grader_missing_aspect": None,
                    "pending_rewrite_vi": None,
                    "pending_rewrite_en": None,
                    "pending_relax_filters": False,
                    "step_timings_ms": _merged_timings(state, "RelevanceGrader", t0),
                }
            return {
                "grader_verdict": "insufficient_web",
                "grader_missing_aspect": "Kho tin cục bộ chưa có dữ kiện về sự kiện này.",
                "pending_rewrite_vi": None,
                "pending_rewrite_en": None,
                "pending_relax_filters": False,
                "step_timings_ms": _merged_timings(state, "RelevanceGrader", t0),
            }

        question = _extract_user_question(state)
        active_plan = plan or QueryPlan(
            intent="news_qa",
            query_vi=question,
            query_en=question,
            filters=SearchFilters(),
        )

        # Deterministic fast-pass when >=2 retrieved chunks have high Cross-Encoder agreement
        # OR quantitative SQL trend analytics already succeeded alongside local sources.
        max_rerank = max((s.rerank_score for s in sources), default=0.0)
        thresh = deps.settings.agent_grader_high_conf_threshold
        sql_satisfied = (not active_plan.needs_sql_stats) or _has_meaningful_sql_data(sql_summary)
        trend_ready = (
            (active_plan.intent == "trend_analytics" or active_plan.needs_sql_stats)
            and _has_meaningful_sql_data(sql_summary)
            and len(sources) >= 1
        )
        multi_src_conf = len(sources) >= 2 and max_rerank >= thresh
        single_src_ultra_conf = len(sources) >= 1 and max_rerank >= max(0.85, thresh)
        cluster_scoped_ready = (
            thresh <= 1.0
            and bool(state.get("forced_cluster_id"))
            and len(sources) >= 1
            and max_rerank >= 0.15
        )
        if (
            (multi_src_conf or single_src_ultra_conf or cluster_scoped_ready) and sql_satisfied
        ) or trend_ready:
            return {
                "grader_verdict": "sufficient",
                "grader_missing_aspect": None,
                "pending_rewrite_vi": None,
                "pending_rewrite_en": None,
                "pending_relax_filters": False,
                "step_timings_ms": _merged_timings(state, "RelevanceGrader", t0),
            }

        context_xml = format_untrusted_context_xml(sources)
        msgs = [
            SystemMessage(content=RELEVANCE_GRADER_SYSTEM_PROMPT_V1),
            HumanMessage(
                content=build_grader_human_prompt_v1(
                    user_question=question,
                    query_plan=active_plan,
                    context_xml=context_xml,
                    sql_stats_summary=sql_summary,
                    loop_count=current_loop,
                    max_loops=max_loops,
                )
            ),
        ]
        res = await deps.llm_router.invoke_structured(GraderDecision, msgs, role="fast")
        decision = res.value
        return {
            "grader_verdict": decision.verdict,
            "grader_missing_aspect": decision.missing_aspect,
            "pending_rewrite_vi": decision.rewritten_query_vi,
            "pending_rewrite_en": decision.rewritten_query_en,
            "pending_relax_filters": decision.relax_filters,
            "llm_provider_used": res.provider_used,
            "step_timings_ms": _merged_timings(state, "RelevanceGrader", t0),
        }

    async def query_rewrite_and_web_fallback(state: OmniNewsGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        current_loop = int(state.get("loop_count", 0))
        next_loop = current_loop + 1
        verdict = state.get("grader_verdict", "insufficient_rewrite")
        question = _extract_user_question(state)
        plan = state.get("query_plan") or QueryPlan(
            intent="news_qa",
            query_vi=question,
            query_en=question,
            filters=SearchFilters(),
        )

        if verdict == "insufficient_web":
            web_q_vi = (state.get("pending_rewrite_vi") or plan.query_vi).strip() or question
            web_q_en = (state.get("pending_rewrite_en") or plan.query_en).strip() or web_q_vi
            ref_utc = _resolve_reference_time(state)
            new_web_sources = await deps.web_fallback.search_and_rerank(
                user_question=question,
                query_vi=web_q_vi,
                query_en=web_q_en,
                reference_time=ref_utc,
            )
            existing_web = list(state.get("web_fallback_sources") or [])
            combined_web = [*existing_web, *new_web_sources]
            history_rewrites = list(state.get("rewritten_queries") or [])
            history_rewrites.append(
                {
                    "loop": str(next_loop),
                    "mode": "web_fallback",
                    "query_vi": web_q_vi,
                    "query_en": web_q_en,
                    "reason": str(state.get("grader_missing_aspect") or ""),
                }
            )
            return {
                "loop_count": next_loop,
                "web_fallback_used": True,
                "web_fallback_sources": combined_web,
                "rewritten_queries": history_rewrites,
                "step_timings_ms": _merged_timings(state, "QueryRewriteAndWebFallback", t0),
            }

        # verdict == "insufficient_rewrite": broaden queries and relax narrow metadata filters
        new_vi = (state.get("pending_rewrite_vi") or plan.query_vi).strip() or question
        new_en = (state.get("pending_rewrite_en") or plan.query_en).strip() or new_vi

        no_local_hits = len(state.get("retrieved_sources") or []) == 0
        relaxed_filters = plan.filters.model_copy(
            update={
                "time_window_hours": None,
                "topics": [],
                "sentiment_filter": None,
                "langs": [],
                "cluster_id": None
                if (no_local_hits or next_loop >= 2 or state.get("pending_relax_filters"))
                else plan.filters.cluster_id,
                "entities_normalized": []
                if (no_local_hits or next_loop >= 2 or state.get("pending_relax_filters"))
                else plan.filters.entities_normalized,
            }
        )
        updated_plan = plan.model_copy(
            update={
                "query_vi": new_vi,
                "query_en": new_en,
                "filters": relaxed_filters,
            }
        )
        history_rewrites = list(state.get("rewritten_queries") or [])
        history_rewrites.append(
            {
                "loop": str(next_loop),
                "query_vi": new_vi,
                "query_en": new_en,
                "reason": str(state.get("grader_missing_aspect") or ""),
            }
        )
        return {
            "loop_count": next_loop,
            "query_plan": updated_plan,
            "rewritten_queries": history_rewrites,
            "step_timings_ms": _merged_timings(state, "QueryRewriteAndWebFallback", t0),
        }

    async def vietnamese_synthesizer(state: OmniNewsGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        question = _extract_user_question(state)
        sources = list(state.get("retrieved_sources") or [])
        if state.get("reference_time_iso") is not None or deps.settings.should_enforce_freshness:
            sources = _filter_fresh_sources(
                sources,
                ref_utc=_resolve_reference_time(state),
                retention_days=deps.settings.news_retention_days,
            )
        sql_summary = state.get("sql_stats_summary")

        if not sources and not _has_meaningful_sql_data(sql_summary):
            return {
                "draft_answer_vi": POLITE_REFUSAL_NO_EVIDENCE_VI_V1,
                "step_timings_ms": _merged_timings(state, "VietnameseSynthesizer", t0),
            }

        context_xml = format_untrusted_context_xml(sources)
        msgs = [
            SystemMessage(content=VIETNAMESE_SYNTHESIZER_SYSTEM_PROMPT_V1),
            HumanMessage(
                content=build_synthesizer_human_prompt_v1(
                    user_question=question,
                    context_xml=context_xml,
                    sql_stats_summary=sql_summary,
                    max_citation_id=len(sources),
                )
            ),
        ]
        stream_res = await deps.llm_router.astream_text(msgs, role="synth")
        return {
            "draft_answer_vi": stream_res.text,
            "synthesis_ttft_ms": stream_res.ttft_ms,
            "llm_provider_used": stream_res.provider_used,
            "step_timings_ms": _merged_timings(state, "VietnameseSynthesizer", t0),
        }

    async def citation_and_language_validator(state: OmniNewsGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        draft = str(state.get("draft_answer_vi") or "").strip()
        sources = list(state.get("retrieved_sources") or [])
        if state.get("reference_time_iso") is not None or deps.settings.should_enforce_freshness:
            sources = _filter_fresh_sources(
                sources,
                ref_utc=_resolve_reference_time(state),
                retention_days=deps.settings.news_retention_days,
            )
        sql_summary = state.get("sql_stats_summary")
        plan = state.get("query_plan")

        has_sql = _has_meaningful_sql_data(sql_summary)
        is_sql_grounded = has_sql and (
            len(sources) == 0
            or (plan is not None and (plan.intent == "trend_analytics" or plan.needs_sql_stats))
        )
        is_honest_refusal = draft == POLITE_REFUSAL_NO_EVIDENCE_VI_V1
        report = validate_and_sanitize_answer(
            draft,
            sources,
            allow_uncited=(is_sql_grounded or is_honest_refusal),
        )
        return {
            "draft_answer_vi": report.sanitized_answer_vi,
            "verification_passed": report.verification_passed,
            "validation_report": report,
            "messages": [AIMessage(content=report.sanitized_answer_vi)],
            "step_timings_ms": _merged_timings(state, "CitationAndLanguageValidator", t0),
        }

    async def polite_refusal(state: OmniNewsGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        sources = list(state.get("retrieved_sources") or [])
        report = validate_and_sanitize_answer(
            POLITE_REFUSAL_OOS_VI_V1,
            sources,
            allow_uncited=True,
        )
        return {
            "draft_answer_vi": report.sanitized_answer_vi,
            "verification_passed": report.verification_passed,
            "validation_report": report,
            "messages": [AIMessage(content=report.sanitized_answer_vi)],
            "step_timings_ms": _merged_timings(state, "PoliteRefusal", t0),
        }

    return {
        "IntentAndBilingualQuery": intent_and_bilingual_query,
        "HybridRetrieveAndRerank": hybrid_retrieve_and_rerank,
        "RelevanceGrader": relevance_grader,
        "QueryRewriteAndWebFallback": query_rewrite_and_web_fallback,
        "VietnameseSynthesizer": vietnamese_synthesizer,
        "CitationAndLanguageValidator": citation_and_language_validator,
        "PoliteRefusal": polite_refusal,
    }


def route_after_intent(
    state: OmniNewsGraphState,
) -> Literal["PoliteRefusal", "HybridRetrieveAndRerank"]:
    """Route out_of_scope questions directly to PoliteRefusal without touching DB/Qdrant."""
    plan = state.get("query_plan")
    if plan is not None and plan.intent == "out_of_scope":
        return "PoliteRefusal"
    return "HybridRetrieveAndRerank"


def make_grader_router(max_loops: int) -> Any:
    """Build conditional router enforcing hard circuit breaker at loop_count >= max_loops."""

    def route_after_grader(
        state: OmniNewsGraphState,
    ) -> Literal["VietnameseSynthesizer", "QueryRewriteAndWebFallback"]:
        loop_count = int(state.get("loop_count", 0))
        verdict = state.get("grader_verdict", "sufficient")
        if verdict == "sufficient" or loop_count >= max_loops:
            return "VietnameseSynthesizer"
        return "QueryRewriteAndWebFallback"

    return route_after_grader
