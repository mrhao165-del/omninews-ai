import asyncio
import json
import time
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, Request

from src.agent.graph import OmniNewsAgentRuntime
from src.agent.state import OmniNewsGraphState, ValidationReport
from src.api.dependencies import get_agent_runtime, typed_rate_limit
from src.api.v1.schemas import (
    EvalBenchmarkConfigRow,
    EvalBenchmarkResponse,
    EvalCompareDelta,
    EvalCompareRequest,
    EvalCompareResponse,
    EvalGate5Summary,
    EvalPipelineRun,
)
from src.core.config import MONOREPO_ROOT, get_settings
from src.retrieval.schemas import RetrievalMode, RetrievedSource

router = APIRouter(prefix="/eval", tags=["Evaluation Arena"])
_BENCHMARK_JSON_PATH = MONOREPO_ROOT / "evals" / "reports" / "benchmark_results.json"


def _compare_rate_limit_rule() -> str:
    return get_settings().api_compare_rate_limit


def _extract_run_payload(
    *,
    pipeline: Literal["naive", "agentic"],
    retrieval_mode: RetrievalMode,
    enable_corrective_loop: bool,
    state: OmniNewsGraphState,
    wall_ms: float,
) -> EvalPipelineRun:
    sources = [s for s in (state.get("retrieved_sources") or []) if isinstance(s, RetrievedSource)]
    val_rep = state.get("validation_report")
    typed_rep = val_rep if isinstance(val_rep, ValidationReport) else None
    timings = {str(k): float(v) for k, v in (state.get("step_timings_ms") or {}).items()}
    return EvalPipelineRun(
        pipeline=pipeline,
        retrieval_mode=retrieval_mode,
        enable_corrective_loop=enable_corrective_loop,
        answer_vi=str(state.get("draft_answer_vi") or ""),
        sources=sources,
        query_plan=state.get("query_plan"),
        step_timings_ms=timings,
        retrieval_telemetry=state.get("retrieval_telemetry"),
        synthesis_ttft_ms=state.get("synthesis_ttft_ms"),
        total_latency_ms=round(wall_ms, 2),
        loop_count=int(state.get("loop_count", 0)),
        web_fallback_used=bool(state.get("web_fallback_used", False)),
        llm_provider_used=str(state.get("llm_provider_used") or "none"),
        validation_report=typed_rep,
    )


@router.post(
    "/compare",
    response_model=EvalCompareResponse,
    summary="Side-by-side Naive Single-Language RAG vs OmniNews Corrective Agentic RAG",
)
@typed_rate_limit(_compare_rate_limit_rule)
async def compare_rag_pipelines(
    request: Request,
    payload: EvalCompareRequest,
    runtime: OmniNewsAgentRuntime = Depends(get_agent_runtime),  # noqa: B008
) -> EvalCompareResponse:
    """Run Config A (Naive Dense) vs Config D (Full Agentic RAG) in parallel on the same query."""
    del request  # Used by slowapi rate limiter decorator

    async def _run_branch(
        *,
        pipeline: Literal["naive", "agentic"],
        mode: RetrievalMode,
        enable_loop: bool,
    ) -> EvalPipelineRun:
        t0 = time.perf_counter()
        state = await runtime.ainvoke_turn(
            payload.question,
            thread_id=f"eval-{pipeline}-{uuid4().hex[:12]}",
            retrieval_mode=mode,
            enable_corrective_loop=enable_loop,
            reference_time=payload.reference_time,
            persist_thread=False,
            run_name="omninews.eval.compare",
            extra_tags=[f"arena:{pipeline}"],
        )
        return _extract_run_payload(
            pipeline=pipeline,
            retrieval_mode=mode,
            enable_corrective_loop=enable_loop,
            state=state,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
        )

    naive_run, agentic_run = await asyncio.gather(
        _run_branch(pipeline="naive", mode="naive_dense", enable_loop=False),
        _run_branch(pipeline="agentic", mode="full_hybrid_rerank", enable_loop=True),
    )

    naive_en = sum(1 for s in naive_run.sources if s.lang == "en")
    agentic_en = sum(1 for s in agentic_run.sources if s.lang == "en")
    naive_cit = (
        naive_run.validation_report.valid_citation_rate if naive_run.validation_report else 0.0
    )
    agentic_cit = (
        agentic_run.validation_report.valid_citation_rate if agentic_run.validation_report else 0.0
    )

    delta = EvalCompareDelta(
        en_sources_delta=agentic_en - naive_en,
        total_sources_delta=len(agentic_run.sources) - len(naive_run.sources),
        citation_rate_delta=round(agentic_cit - naive_cit, 4),
        latency_delta_ms=round(agentic_run.total_latency_ms - naive_run.total_latency_ms, 2),
        agentic_used_corrective_loop=(agentic_run.loop_count > 0 or agentic_run.web_fallback_used),
    )

    return EvalCompareResponse(
        question=payload.question,
        naive=naive_run,
        agentic=agentic_run,
        delta_summary=delta,
    )


def _read_benchmark_report_sync(path: Path) -> EvalBenchmarkResponse:
    if not path.is_file():
        return EvalBenchmarkResponse(available=False)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        configs = [EvalBenchmarkConfigRow.model_validate(item) for item in raw.get("configs", [])]
        gate5_raw = raw.get("gate5")
        gate5 = EvalGate5Summary.model_validate(gate5_raw) if gate5_raw else None
        return EvalBenchmarkResponse(
            available=True,
            generated_at_utc=raw.get("generated_at_utc"),
            total_samples=int(raw.get("total_samples", 0)),
            reference_time_iso=raw.get("reference_time_iso"),
            judge_backend=raw.get("judge_backend"),
            embeddings_backend=raw.get("embeddings_backend"),
            configs=configs,
            gate5=gate5,
        )
    except Exception:
        return EvalBenchmarkResponse(available=False)


@router.get(
    "/benchmark",
    response_model=EvalBenchmarkResponse,
    summary="Latest verified Phase 5 RAGAS Ablation Study & GATE 5 scorecard metrics",
)
async def get_eval_benchmark() -> EvalBenchmarkResponse:
    """Serve the latest machine-readable RAGAS Ablation benchmark report safely."""
    return await asyncio.to_thread(_read_benchmark_report_sync, _BENCHMARK_JSON_PATH)
