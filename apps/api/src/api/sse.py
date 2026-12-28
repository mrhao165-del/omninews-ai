import time
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import structlog
from fastapi import Request

from src.agent.graph import OmniNewsAgentRuntime
from src.agent.llm_router import (
    AllLLMProvidersFailedError,
    MidStreamInterruptedError,
    close_async_stream,
    extract_message_text,
)
from src.agent.state import ValidationReport
from src.api.v1.schemas import (
    AgentStepEvent,
    ChatStreamRequest,
    DoneEvent,
    ErrorEvent,
    SourcesSelectedEvent,
    TokenDeltaEvent,
    VerificationReportEvent,
)
from src.retrieval.schemas import QueryPlan, RetrievalTelemetry, RetrievedSource

logger = structlog.get_logger(__name__)

_TRACKED_NODES = frozenset(
    {
        "IntentAndBilingualQuery",
        "HybridRetrieveAndRerank",
        "RelevanceGrader",
        "QueryRewriteAndWebFallback",
        "VietnameseSynthesizer",
        "CitationAndLanguageValidator",
        "PoliteRefusal",
    }
)


def _build_node_detail(node_name: str, output: dict[str, Any]) -> dict[str, Any]:
    """Extract lightweight telemetry dictionary per completed LangGraph node."""
    if node_name == "IntentAndBilingualQuery":
        plan = output.get("query_plan")
        if isinstance(plan, QueryPlan):
            return {
                "intent": plan.intent,
                "query_vi": plan.query_vi,
                "query_en": plan.query_en,
                "needs_sql_stats": plan.needs_sql_stats,
                "fast_path": output.get("llm_provider_used") == "none",
            }
        return {}

    if node_name == "HybridRetrieveAndRerank":
        tel = output.get("retrieval_telemetry")
        srcs = output.get("retrieved_sources")
        detail: dict[str, Any] = {
            "sources_count": len(srcs) if isinstance(srcs, list) else 0,
            "sql_stats_present": bool(output.get("sql_stats_summary")),
        }
        if isinstance(tel, RetrievalTelemetry):
            detail.update(tel.model_dump())
        return detail

    if node_name == "RelevanceGrader":
        return {
            "verdict": output.get("grader_verdict", "sufficient"),
            "missing_aspect": output.get("grader_missing_aspect"),
        }

    if node_name == "QueryRewriteAndWebFallback":
        return {
            "loop_count": int(output.get("loop_count", 0)),
            "web_fallback_used": bool(output.get("web_fallback_used", False)),
            "rewritten_queries": output.get("rewritten_queries") or [],
        }

    if node_name == "VietnameseSynthesizer":
        return {
            "llm_provider_used": str(output.get("llm_provider_used") or "none"),
            "synthesis_ttft_ms": output.get("synthesis_ttft_ms"),
        }

    if node_name in ("CitationAndLanguageValidator", "PoliteRefusal"):
        return {
            "verification_passed": bool(output.get("verification_passed", False)),
        }

    return {}


async def stream_agent_sse(
    request: Request,
    runtime: OmniNewsAgentRuntime,
    payload: ChatStreamRequest,
) -> AsyncIterator[dict[str, str]]:
    """Bridge OmniNewsGraph astream_events(v2) into strongly-typed SSE frames."""
    thread_id = payload.thread_id or str(uuid4())
    t_req_start = time.perf_counter()
    node_started_at: dict[str, float] = {}

    emitted_tokens: list[str] = []
    emitted_any_token = False
    ttft_ms: float | None = None
    loop_count = 0
    llm_provider_used = "none"
    verification_passed = False
    final_answer_vi = ""
    step_timings_ms: dict[str, float] = {}

    event_stream = runtime.astream_turn_events(
        payload.question,
        thread_id=thread_id,
        retrieval_mode=payload.retrieval_mode,
        search_scope_days=payload.search_scope_days,
        enable_corrective_loop=payload.enable_corrective_loop,
        forced_cluster_id=str(payload.cluster_id) if payload.cluster_id else None,
    )
    try:
        try:
            async for ev in event_stream:
                if await request.is_disconnected():
                    logger.info("sse_client_disconnected_early", thread_id=thread_id)
                    return

                kind = str(ev.get("event") or "")
                name = str(ev.get("name") or "")
                meta = ev.get("metadata") or {}
                data = ev.get("data") or {}

                if kind == "on_chain_start" and name in _TRACKED_NODES:
                    node_started_at[name] = time.perf_counter()
                    step_ev = AgentStepEvent(
                        node=name,
                        status="started",
                        duration_ms=0.0,
                        detail={},
                    )
                    yield {"event": "agent_step", "data": step_ev.model_dump_json()}
                    continue

                if kind == "on_chat_model_stream" and (
                    meta.get("langgraph_node") == "VietnameseSynthesizer"
                ):
                    chunk_msg = data.get("chunk")
                    raw_content = getattr(chunk_msg, "content", "")
                    delta = extract_message_text(raw_content)
                    if not delta or (not emitted_any_token and not delta.strip()):
                        continue
                    if not emitted_any_token:
                        ttft_ms = round((time.perf_counter() - t_req_start) * 1000.0, 2)
                        emitted_any_token = True
                    emitted_tokens.append(delta)
                    yield {
                        "event": "token_delta",
                        "data": TokenDeltaEvent(delta=delta).model_dump_json(),
                    }
                    continue

                if kind == "on_chain_end" and name in _TRACKED_NODES:
                    raw_out = data.get("output")
                    output: dict[str, Any] = raw_out if isinstance(raw_out, dict) else {}

                    started_t = node_started_at.get(name)
                    if isinstance(output.get("step_timings_ms"), dict):
                        step_timings_ms = {
                            str(k): float(v) for k, v in output["step_timings_ms"].items()
                        }
                    dur_ms = (
                        round((time.perf_counter() - started_t) * 1000.0, 2)
                        if started_t is not None
                        else float(step_timings_ms.get(name, 0.0))
                    )

                    if "loop_count" in output:
                        loop_count = int(output["loop_count"])
                    if output.get("llm_provider_used"):
                        llm_provider_used = str(output["llm_provider_used"])
                    if "verification_passed" in output:
                        verification_passed = bool(output["verification_passed"])
                    if output.get("draft_answer_vi"):
                        final_answer_vi = str(output["draft_answer_vi"])

                    done_step = AgentStepEvent(
                        node=name,
                        status="completed",
                        duration_ms=dur_ms,
                        detail=_build_node_detail(name, output),
                    )
                    yield {"event": "agent_step", "data": done_step.model_dump_json()}

                    if name in (
                        "HybridRetrieveAndRerank",
                        "VietnameseSynthesizer",
                        "CitationAndLanguageValidator",
                    ):
                        raw_srcs = output.get("retrieved_sources")
                        if isinstance(raw_srcs, list):
                            typed_srcs = [s for s in raw_srcs if isinstance(s, RetrievedSource)]
                            yield {
                                "event": "sources_selected",
                                "data": SourcesSelectedEvent(sources=typed_srcs).model_dump_json(),
                            }

                    # Non-streaming refusal branches (PoliteRefusal / No-Evidence) must still
                    # emit a token_delta frame before verification_report for UI rendering.
                    if name in ("VietnameseSynthesizer", "PoliteRefusal") and not emitted_any_token:
                        refusal_or_draft = str(output.get("draft_answer_vi") or "").strip()
                        if refusal_or_draft:
                            ttft_ms = round((time.perf_counter() - t_req_start) * 1000.0, 2)
                            emitted_any_token = True
                            emitted_tokens.append(refusal_or_draft)
                            yield {
                                "event": "token_delta",
                                "data": TokenDeltaEvent(delta=refusal_or_draft).model_dump_json(),
                            }

                    if name in ("CitationAndLanguageValidator", "PoliteRefusal"):
                        rep = output.get("validation_report")
                        if isinstance(rep, ValidationReport):
                            if rep.sanitized_answer_vi:
                                final_answer_vi = rep.sanitized_answer_vi
                            yield {
                                "event": "verification_report",
                                "data": VerificationReportEvent(report=rep).model_dump_json(),
                            }
        finally:
            await close_async_stream(event_stream)

        total_ms = round((time.perf_counter() - t_req_start) * 1000.0, 2)
        if not final_answer_vi and emitted_tokens:
            final_answer_vi = "".join(emitted_tokens).strip()
        done_ev = DoneEvent(
            thread_id=thread_id,
            total_latency_ms=total_ms,
            ttft_ms=ttft_ms if ttft_ms is not None else total_ms,
            loop_count=loop_count,
            llm_provider_used=llm_provider_used,
            verification_passed=verification_passed,
            final_answer_vi=final_answer_vi,
            step_timings_ms=step_timings_ms,
        )
        yield {"event": "done", "data": done_ev.model_dump_json()}

    except AllLLMProvidersFailedError as exc:
        logger.warning("sse_all_llm_providers_failed", thread_id=thread_id, error=str(exc)[:240])
        err_ev = ErrorEvent(
            code="llm_unavailable",
            message=(
                "Hệ thống tạm thời chạm giới hạn gọi các mô hình AI dự phòng. "
                "Vui lòng thử lại sau ít giây."
            ),
        )
        yield {"event": "error", "data": err_ev.model_dump_json()}
    except MidStreamInterruptedError as exc:
        logger.warning(
            "sse_mid_stream_interrupted",
            thread_id=thread_id,
            provider=exc.provider,
            partial_chars=exc.partial_chars,
            reason=exc.reason[:200],
        )
        err_ev = ErrorEvent(
            code="stream_interrupted",
            message=(
                "Luồng tổng hợp bị gián đoạn giữa chừng từ nhà cung cấp AI. Vui lòng thử lại."
            ),
        )
        yield {"event": "error", "data": err_ev.model_dump_json()}
    except Exception as exc:
        logger.exception("sse_stream_unhandled_error", thread_id=thread_id, error=str(exc)[:240])
        err_ev = ErrorEvent(
            code="internal_error",
            message="Đã xảy ra lỗi khi xử lý luồng phân tích thời sự. Vui lòng thử lại.",
        )
        yield {"event": "error", "data": err_ev.model_dump_json()}
