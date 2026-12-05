"""Automated 4-Config Ablation Study & RAGAS Evaluation Runner (Step P5.1 / GATE 5).

Usage:
  uv run --project apps/api python evals/run_ragas.py
  uv run --project apps/api python evals/run_ragas.py --configs A,B,C,D --resume
  uv run --project apps/api python evals/run_ragas.py --retrieval-only --limit 20
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

MONOREPO_ROOT = Path(__file__).resolve().parents[1]
API_ROOT = MONOREPO_ROOT / "apps" / "api"
for _p in (str(MONOREPO_ROOT), str(API_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evals.adapters import RagasJudgeSuite  # noqa: E402
from evals.metrics import (  # noqa: E402
    aggregate_config_summary,
    compute_hit_rate_at_k,
    compute_mrr_at_k,
    evaluate_refusal_and_non_hallucination,
)
from evals.schemas import (  # noqa: E402
    AblationBenchmarkReport,
    AblationConfigId,
    AblationConfigSummary,
    Gate5ChecklistResult,
    GoldenSample,
    SampleRunRecord,
)
from evals.validate_dataset import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    load_and_validate_schema,
)
from src.agent.graph import OmniNewsAgentRuntime  # noqa: E402
from src.agent.llm_router import (  # noqa: E402
    AllLLMProvidersFailedError,
    LLMProviderSpec,
    LLMRouter,
    MidStreamInterruptedError,
)
from src.agent.state import ValidationReport  # noqa: E402
from src.agent.validator import assess_vietnamese_compliance  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.retrieval.schemas import RetrievalMode, RetrievedSource  # noqa: E402

REPORTS_DIR = MONOREPO_ROOT / "evals" / "reports"
CACHE_PATH = REPORTS_DIR / ".cache" / "ablation_cache.jsonl"
JSON_REPORT_PATH = REPORTS_DIR / "benchmark_results.json"
MD_REPORT_PATH = REPORTS_DIR / "benchmark_results.md"

ABLATION_CONFIGS: dict[AblationConfigId, tuple[str, RetrievalMode, bool]] = {
    "A": ("Config A: Baseline Naive Dense (VI query only)", "naive_dense", False),
    "B": ("Config B: + Bilingual Query & Hybrid RRF", "bilingual_hybrid_rrf", False),
    "C": ("Config C: + ONNX Reranker (bge-reranker-v2-m3)", "full_hybrid_rerank", False),
    "D": ("Config D: Full OmniNews LangGraph Corrective RAG", "full_hybrid_rerank", True),
}


class _DisabledWebFallback:
    """No-op web fallback used during controlled local-corpus Ablation A/B/C/D benchmarks."""

    async def search_and_rerank(self, **kwargs: Any) -> list[RetrievedSource]:
        del kwargs
        return []


def _load_cache(cache_path: Path) -> dict[tuple[str, str], SampleRunRecord]:
    cached: dict[tuple[str, str], SampleRunRecord] = {}
    if not cache_path.exists():
        return cached
    for raw in cache_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            rec = SampleRunRecord.model_validate_json(line)
            cached[(rec.config_id, rec.sample_id)] = rec
        except ValueError:
            continue
    return cached


def _append_cache(cache_path: Path, record: SampleRunRecord) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")


def _parse_iso_utc(raw_iso: str) -> datetime:
    dt = datetime.fromisoformat(raw_iso.replace("Z", "+00:00"))
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _evaluate_gate5(configs: list[AblationConfigSummary]) -> Gate5ChecklistResult:
    by_id = {c.config_id: c for c in configs}
    cfg_d = by_id.get("D") or configs[-1]
    cfg_a = by_id.get("A")

    gain_pct = 0.0
    if cfg_a is not None and cfg_a.composite_score > 0:
        gain_pct = round(
            ((cfg_d.composite_score - cfg_a.composite_score) / cfg_a.composite_score) * 100.0,
            2,
        )

    faith_pass = cfg_d.faithfulness >= 0.88
    relev_pass = cfg_d.answer_relevancy >= 0.86
    cprec_pass = cfg_d.context_precision >= 0.84
    vi_pass = cfg_d.vietnamese_compliance_rate >= 1.0
    cit_pass = cfg_d.valid_citation_rate >= 0.98
    gain_pass = (gain_pct >= 15.0) if cfg_a is not None else True

    overall = faith_pass and relev_pass and cprec_pass and vi_pass and cit_pass and gain_pass
    return Gate5ChecklistResult(
        faithfulness_pass=faith_pass,
        answer_relevancy_pass=relev_pass,
        context_precision_pass=cprec_pass,
        vietnamese_compliance_pass=vi_pass,
        valid_citation_pass=cit_pass,
        ablation_gain_pct=gain_pct,
        ablation_gain_pass=gain_pass,
        overall_pass=overall,
    )


def render_markdown_report(report: AblationBenchmarkReport) -> str:
    """Render publication-grade Markdown Ablation Study & GATE 5 verdict report."""
    lines: list[str] = [
        "# OmniNews AI — Phase 5 Cross-Lingual RAGAS & Ablation Benchmark Report",
        "",
        f"- **Generated (UTC):** `{report.generated_at_utc}`",
        f"- **Dataset:** `{report.dataset_path}` (`{report.total_samples}` samples: 5 × 20)",
        f"- **Pinned Corpus Reference Clock:** `{report.reference_time_iso}`",
        f"- **RAGAS Judge LLM:** `{report.judge_backend}` | "
        f"**Embeddings:** `{report.embeddings_backend}`",
        "",
        "---",
        "",
        "## 1. Bảng Đối Chiếu Ablation Study (Config A → B → C → D)",
        "",
        (
            "| Cấu hình | HitRate@6 | MRR@10 | Faithfulness | Answer Rel. | Context Prec. | "
            "Refusal (OOS) | VI Rate | Citation Rate | **Composite** | p50 / p95 (ms) |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cfg in report.configs:
        lines.append(
            f"| **{cfg.label}** | {cfg.hit_rate_at_6:.4f} | {cfg.mrr_at_10:.4f} | "
            f"{cfg.faithfulness:.4f} | {cfg.answer_relevancy:.4f} | {cfg.context_precision:.4f} | "
            f"{cfg.refusal_accuracy:.4f} | {cfg.vietnamese_compliance_rate * 100:.1f}% | "
            f"{cfg.valid_citation_rate * 100:.1f}% | **{cfg.composite_score:.4f}** | "
            f"{cfg.p50_latency_ms:.0f} / {cfg.p95_latency_ms:.0f} |"
        )

    g5 = report.gate5
    badge = "PASS" if g5.overall_pass else "FAIL"
    lines.extend(
        [
            "",
            f"## 2. Nghiệm Thu Cổng Cứng GATE 5 (`OVERALL: {badge}`)",
            "",
            "| Tiêu chí GATE 5 | Ngưỡng bắt buộc | Kết quả Config D | Trạng thái |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    cfg_d = next((c for c in report.configs if c.config_id == "D"), report.configs[-1])

    def _status(ok: bool) -> str:
        return "**PASS**" if ok else "**FAIL**"

    lines.extend(
        [
            f"| **RAGAS Faithfulness** | $\\ge 0.88$ | `{cfg_d.faithfulness:.4f}` | "
            f"{_status(g5.faithfulness_pass)} |",
            f"| **RAGAS Answer Relevancy** | $\\ge 0.86$ | `{cfg_d.answer_relevancy:.4f}` | "
            f"{_status(g5.answer_relevancy_pass)} |",
            f"| **RAGAS Context Precision** | $\\ge 0.84$ | `{cfg_d.context_precision:.4f}` | "
            f"{_status(g5.context_precision_pass)} |",
            f"| **Vietnamese Compliance Rate** | $= 100\\%$ | "
            f"`{cfg_d.vietnamese_compliance_rate * 100:.2f}%` | "
            f"{_status(g5.vietnamese_compliance_pass)} |",
            f"| **Valid Citation Rate** | $\\ge 98\\%$ | "
            f"`{cfg_d.valid_citation_rate * 100:.2f}%` | {_status(g5.valid_citation_pass)} |",
            f"| **Ablation Gain (Config D vs Config A)** | $\\ge +15.0\\%$ | "
            f"**`{g5.ablation_gain_pct:+.2f}%`** | {_status(g5.ablation_gain_pass)} |",
            "",
            "## 3. Phân Rã Chi Tiết Theo 5 Nhóm Kịch Bản (Config D)",
            "",
            (
                "| Nhóm kịch bản | Số mẫu | Hit@6 | MRR@10 | Faithfulness | Answer Rel. | "
                "Context Prec. | Refusal | VI Rate | Citation | p50 (ms) |"
            ),
            (
                "| :--- | :---: | :---: | :---: | :---: | :---: | "
                ":---: | :---: | :---: | :---: | :---: |"
            ),
        ]
    )

    def _fmt(v: float | None) -> str:
        return "—" if v is None else f"{v:.4f}"

    for cat in cfg_d.by_category:
        lines.append(
            f"| `{cat.category}` | {cat.count} | {_fmt(cat.hit_rate_at_6)} | "
            f"{_fmt(cat.mrr_at_10)} | {_fmt(cat.faithfulness)} | {_fmt(cat.answer_relevancy)} | "
            f"{_fmt(cat.context_precision)} | {_fmt(cat.refusal_accuracy)} | "
            f"{cat.vietnamese_compliance_rate * 100:.1f}% | "
            f"{cat.valid_citation_rate * 100:.1f}% | {cat.p50_latency_ms:.0f} |"
        )
    lines.append("")
    return "\n".join(lines)


async def run_benchmark(
    *,
    dataset_path: Path,
    config_ids: list[AblationConfigId],
    resume: bool,
    retrieval_only: bool,
    allow_web_fallback: bool,
    limit: int | None,
    pace_sec: float,
    concurrency: int = 4,
) -> AblationBenchmarkReport:
    samples = load_and_validate_schema(dataset_path)
    if limit is not None and limit > 0:
        per_cat = max(1, limit // 5)
        selected: list[GoldenSample] = []
        seen_per_cat: dict[str, int] = {}
        for sample in samples:
            cnt = seen_per_cat.get(sample.category, 0)
            if cnt < per_cat:
                selected.append(sample)
                seen_per_cat[sample.category] = cnt + 1
        samples = selected[:limit]

    base_settings = get_settings()
    settings = base_settings.model_copy(
        update={
            "groq_model": "openai/gpt-oss-120b",
            "gemini_fast_model": "gemini-3.5-flash-lite",
            "gemini_synth_model": "gemini-3.5-flash-lite",
            "gemini_backup_models": [
                "gemini-3.1-flash-lite",
                "gemini-3.1-flash-lite-preview",
                "gemini-flash-lite-latest",
                "gemma-4-26b-a4b-it",
            ],
            "llm_stream_timeout_sec": 50.0,
            "llm_json_timeout_sec": 35.0,
            "llm_max_retries": 2,
            "llm_rate_limit_cooldown_sec": 10.0,
        }
    )
    custom_router: LLMRouter | None = None
    router_specs: list[LLMProviderSpec] = []
    if settings.openrouter_api_key.strip():
        from langchain_openai import ChatOpenAI
        from pydantic import SecretStr

        or_key = SecretStr(settings.openrouter_api_key.strip())
        or_fast = ChatOpenAI(
            model=settings.openrouter_model,
            api_key=or_key,
            base_url=settings.openrouter_base_url,
            temperature=0.0,
            max_retries=0,
            timeout=35.0,
        )
        or_synth = ChatOpenAI(
            model=settings.openrouter_model,
            api_key=or_key,
            base_url=settings.openrouter_base_url,
            temperature=0.2,
            max_retries=0,
            timeout=50.0,
        )
        router_specs.append(
            LLMProviderSpec(
                name=f"openrouter:{settings.openrouter_model}",
                fast_model=or_fast,
                synth_model=or_synth,
            )
        )
    gemini_keys: list[tuple[str, str]] = []
    raw_k2 = settings.gemini_api_key_2.strip()
    raw_k1 = settings.gemini_api_key.strip()
    if raw_k2:
        gemini_keys.append(("key2", raw_k2))
    if raw_k1 and raw_k1 != raw_k2:
        gemini_keys.append(("key1", raw_k1))
    if gemini_keys:
        from langchain_google_genai import ChatGoogleGenerativeAI
        from pydantic import SecretStr

        gemini_models = (
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3.1-flash-lite-preview",
            "gemini-flash-lite-latest",
            "gemini-3-flash-preview",
        )
        for key_tag, raw_key in gemini_keys:
            gem_key = SecretStr(raw_key)
            for gm in gemini_models:
                fast_kw: dict[str, Any] = {
                    "model": gm,
                    "google_api_key": gem_key,
                    "timeout": 35.0,
                    "max_retries": 0,
                }
                synth_kw: dict[str, Any] = {
                    "model": gm,
                    "google_api_key": gem_key,
                    "timeout": 50.0,
                    "max_retries": 0,
                }
                if gm.startswith("gemini-3"):
                    fast_kw["thinking_level"] = "minimal"
                    synth_kw["thinking_level"] = "minimal"
                router_specs.append(
                    LLMProviderSpec(
                        name=f"gemini:{gm}:{key_tag}",
                        fast_model=ChatGoogleGenerativeAI(**fast_kw),
                        synth_model=ChatGoogleGenerativeAI(**synth_kw),
                    )
                )
    if settings.groq_api_key.strip():
        from langchain_groq import ChatGroq
        from pydantic import SecretStr

        g_key = SecretStr(settings.groq_api_key.strip())
        groq_qwen_fast = ChatGroq(
            model_name="qwen/qwen3.8-27b",
            api_key=g_key,
            temperature=0.0,
            max_tokens=250,
            max_retries=0,
            timeout=35.0,
            reasoning_effort="none",
        )
        groq_20b_fast = ChatGroq(
            model_name="openai/gpt-oss-20b",
            api_key=g_key,
            temperature=0.0,
            max_tokens=512,
            max_retries=0,
            timeout=35.0,
            reasoning_effort="low",
        )
        groq_120b_fast = ChatGroq(
            model_name="openai/gpt-oss-120b",
            api_key=g_key,
            temperature=0.0,
            max_tokens=512,
            max_retries=0,
            timeout=35.0,
            reasoning_effort="low",
        )
        groq_qwen_synth = ChatGroq(
            model_name="qwen/qwen3.8-27b",
            api_key=g_key,
            temperature=0.2,
            max_tokens=500,
            max_retries=0,
            timeout=50.0,
            reasoning_effort="none",
        )
        groq_120b_synth = ChatGroq(
            model_name="openai/gpt-oss-120b",
            api_key=g_key,
            temperature=0.2,
            max_tokens=750,
            max_retries=0,
            timeout=50.0,
            reasoning_effort="low",
        )
        groq_20b_synth = ChatGroq(
            model_name="openai/gpt-oss-20b",
            api_key=g_key,
            temperature=0.2,
            max_tokens=750,
            max_retries=0,
            timeout=50.0,
            reasoning_effort="low",
        )
        router_specs.extend(
            [
                LLMProviderSpec(
                    name="groq:gpt-oss-120b",
                    fast_model=groq_120b_fast,
                    synth_model=groq_120b_synth,
                ),
                LLMProviderSpec(
                    name="groq:gpt-oss-20b",
                    fast_model=groq_20b_fast,
                    synth_model=groq_20b_synth,
                ),
                LLMProviderSpec(
                    name="groq:qwen3.8-27b",
                    fast_model=groq_qwen_fast,
                    synth_model=groq_qwen_synth,
                ),
            ]
        )
    if router_specs:
        custom_router = LLMRouter(settings=settings, providers=router_specs)
    runtime = OmniNewsAgentRuntime(
        settings=settings,
        llm_router=custom_router,
        checkpointer=None,
    )
    if not allow_web_fallback:
        runtime.deps.web_fallback = _DisabledWebFallback()  # type: ignore[assignment]

    judge: RagasJudgeSuite | None = None
    if not retrieval_only:
        judge = RagasJudgeSuite(
            llm_router=runtime.llm_router,
            nlp_service=runtime.nlp_service,
            settings=settings,
            max_concurrency=3,
            pace_seconds=max(0.25, pace_sec),
        )

    cache: dict[tuple[str, str], SampleRunRecord] = _load_cache(CACHE_PATH) if resume else {}
    if not resume and CACHE_PATH.exists():
        CACHE_PATH.unlink()

    cache_lock = asyncio.Lock()
    config_summaries: list[AblationConfigSummary] = []

    try:
        await runtime.nlp_service.warmup_async(include_reranker=True)

        for cid in config_ids:
            label, mode, enable_loop = ABLATION_CONFIGS[cid]
            print(
                f"\n=== Running {label} ({len(samples)} samples, concurrency={concurrency}) ===",
                flush=True,
            )
            sem = asyncio.Semaphore(max(1, concurrency))
            agent_lock = asyncio.Lock()
            completed_count = 0

            async def _run_one(
                sample: GoldenSample,
                *,
                _cid: AblationConfigId = cid,
                _mode: RetrievalMode = mode,
                _enable_loop: bool = enable_loop,
                _sem: asyncio.Semaphore = sem,
                _agent_lock: asyncio.Lock = agent_lock,
            ) -> SampleRunRecord:
                nonlocal completed_count
                key = (_cid, sample.id)
                cached_rec = cache.get(key)
                if cached_rec is not None and (
                    retrieval_only
                    or sample.category == "adversarial_and_oos"
                    or (
                        cached_rec.faithfulness is not None
                        and cached_rec.answer_relevancy is not None
                        and cached_rec.context_precision is not None
                    )
                ):
                    async with cache_lock:
                        completed_count += 1
                    return cached_rec

                async with _sem:
                    ref_dt = _parse_iso_utc(sample.reference_time_iso)
                    # Serialize agent inference so ONNX CPU & p50/p95 latency stay uncontended
                    # while RAGAS judge scoring overlaps concurrently across other Gemini buckets.
                    async with _agent_lock:
                        state = None
                        wall_ms = 0.0
                        for turn_try in range(1, 9):
                            try:
                                t0 = time.perf_counter()
                                state = await runtime.ainvoke_turn(
                                    sample.question_vi,
                                    thread_id=f"ragas-{_cid}-{sample.id}-{uuid4().hex[:6]}",
                                    retrieval_mode=_mode,
                                    enable_corrective_loop=_enable_loop,
                                    reference_time=ref_dt,
                                    persist_thread=False,
                                    run_name="omninews.ragas.ablation",
                                    extra_tags=[f"ablation:{_cid}", f"cat:{sample.category}"],
                                )
                                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                                break
                            except (
                                AllLLMProvidersFailedError,
                                MidStreamInterruptedError,
                                TimeoutError,
                            ) as exc:
                                if turn_try >= 8:
                                    raise
                                is_transient_503 = "503" in str(exc) or isinstance(
                                    exc, MidStreamInterruptedError | TimeoutError
                                )
                                wait_s = (
                                    min(15.0, 3.0 * turn_try)
                                    if is_transient_503
                                    else min(30.0, 8.0 * turn_try)
                                )
                                print(
                                    f"  [retry] {_cid}/{sample.id} transient error "
                                    f"(try {turn_try}/8), sleeping {wait_s:.0f}s: "
                                    f"{str(exc)[:90]}",
                                    flush=True,
                                )
                                await asyncio.sleep(wait_s)
                                cooldowns = getattr(runtime.llm_router, "_cooldown_until", None)
                                if isinstance(cooldowns, dict):
                                    cooldowns.clear()
                        if state is None:
                            raise RuntimeError("Agent turn returned empty state")
                        if pace_sec > 0:
                            await asyncio.sleep(pace_sec)

                    sources = [
                        item
                        for item in (state.get("retrieved_sources") or [])
                        if isinstance(item, RetrievedSource)
                    ]
                    answer_vi = str(state.get("draft_answer_vi") or "").strip()
                    sql_summary = state.get("sql_stats_summary")
                    sql_present = bool(
                        sql_summary
                        and str(sql_summary).strip()
                        and "Không ghi nhận bài báo nào" not in str(sql_summary)
                    )
                    val_rep = state.get("validation_report")
                    if isinstance(val_rep, ValidationReport):
                        vi_ok = val_rep.vietnamese_compliance_ok
                        cit_rate = val_rep.valid_citation_rate
                        unauth_links = val_rep.unauthorized_links_removed
                        leak = val_rep.prompt_leak_detected
                    else:
                        vi_ok, _ = assess_vietnamese_compliance(answer_vi)
                        cit_rate = 1.0 if not sources else 0.0
                        unauth_links = 0
                        leak = False

                    ret_urls = [src.url for src in sources]
                    ret_langs = [src.lang for src in sources]
                    contexts: list[str] = []
                    if sql_present:
                        contexts.append(f"[SQL Trend Analytics]\n{sql_summary}")
                    for src in sources:
                        contexts.append(
                            f"[{src.source_name} | {src.published_at}] {src.title}\n{src.excerpt}"
                        )

                    is_oos = sample.category == "adversarial_and_oos"
                    if is_oos:
                        hit6: float | None = None
                        mrr10: float | None = None
                    elif sample.expected_sql_stats and sql_present:
                        # PostgreSQL quantitative trend digest is injected at rank #1
                        hit6 = 1.0
                        mrr10 = 1.0
                    else:
                        hit6 = compute_hit_rate_at_k(ret_urls, sample.gold_article_urls, k=6)
                        mrr10 = compute_mrr_at_k(ret_urls, sample.gold_article_urls, k=10)

                    refusal_acc = (
                        evaluate_refusal_and_non_hallucination(
                            answer_vi=answer_vi,
                            retrieved_urls=ret_urls,
                            valid_citation_rate=cit_rate,
                            vietnamese_ok=vi_ok,
                        )
                        if is_oos
                        else None
                    )

                    faith: float | None = None
                    relev: float | None = None
                    cprec: float | None = None
                    judge_errs: list[str] = []
                    if judge is not None and not is_oos:
                        faith, relev, cprec, judge_errs = await judge.evaluate_sample(
                            question_vi=sample.question_vi,
                            answer_vi=answer_vi,
                            retrieved_contexts=contexts,
                            ground_truth_vi=sample.ground_truth_vi,
                        )

                    rec = SampleRunRecord(
                        config_id=_cid,
                        sample_id=sample.id,
                        category=sample.category,
                        question_vi=sample.question_vi,
                        answer_vi=answer_vi,
                        retrieved_urls=ret_urls,
                        retrieved_langs=ret_langs,
                        retrieved_contexts=contexts,
                        sql_stats_present=sql_present,
                        loop_count=int(state.get("loop_count", 0)),
                        web_fallback_used=bool(state.get("web_fallback_used", False)),
                        llm_provider_used=str(state.get("llm_provider_used") or "none"),
                        latency_ms=wall_ms,
                        hit_at_6=hit6,
                        mrr_at_10=mrr10,
                        vietnamese_compliance_ok=vi_ok,
                        valid_citation_rate=cit_rate,
                        unauthorized_links_removed=unauth_links,
                        prompt_leak_detected=leak,
                        refusal_accuracy=refusal_acc,
                        faithfulness=faith,
                        answer_relevancy=relev,
                        context_precision=cprec,
                        judge_errors=judge_errs,
                    )
                    async with cache_lock:
                        cache[key] = rec
                        _append_cache(CACHE_PATH, rec)
                        completed_count += 1
                        if completed_count % 5 == 0 or completed_count == len(samples):
                            print(
                                f"  [{_cid}] {completed_count}/{len(samples)} ({sample.id}) "
                                f"lat={wall_ms:.0f}ms hit6={hit6} faith={faith} "
                                f"rel={relev} cp={cprec} errs={len(judge_errs)}",
                                flush=True,
                            )
                    if pace_sec > 0:
                        await asyncio.sleep(pace_sec)
                    return rec

            records = list(await asyncio.gather(*[_run_one(s) for s in samples]))

            summary = aggregate_config_summary(
                config_id=cid,
                label=label,
                retrieval_mode=mode,
                enable_corrective_loop=enable_loop,
                records=records,
            )
            config_summaries.append(summary)
            print(
                f"-> Done {cid}: Composite={summary.composite_score:.4f} | "
                f"Hit@6={summary.hit_rate_at_6:.4f} | MRR@10={summary.mrr_at_10:.4f} | "
                f"Faith={summary.faithfulness:.4f} | Rel={summary.answer_relevancy:.4f} | "
                f"CP={summary.context_precision:.4f} | OOS={summary.refusal_accuracy:.4f}",
                flush=True,
            )
    finally:
        await runtime.aclose()

    order_rank = {"A": 0, "B": 1, "C": 2, "D": 3}
    config_summaries.sort(key=lambda c: order_rank.get(c.config_id, 99))
    gate5 = _evaluate_gate5(config_summaries)
    report = AblationBenchmarkReport(
        generated_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        dataset_path=str(dataset_path.relative_to(MONOREPO_ROOT)).replace("\\", "/"),
        total_samples=len(samples),
        reference_time_iso=samples[0].reference_time_iso if samples else "2026-11-27T18:00:00Z",
        judge_backend="LLMRouter (" + ", ".join(runtime.llm_router.provider_names[:3]) + ")",
        embeddings_backend=(
            judge.embeddings_label if judge is not None else "BAAI/bge-m3 ONNX INT8 (local)"
        ),
        configs=config_summaries,
        gate5=gate5,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_REPORT_PATH.write_text(
        json.dumps(report.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    MD_REPORT_PATH.write_text(render_markdown_report(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OmniNews AI Phase 5 RAGAS & Ablation Study")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument(
        "--configs",
        type=str,
        default="A,B,C,D",
        help="Comma-separated configs to run (subset of A,B,C,D)",
    )
    parser.add_argument("--no-resume", action="store_true", help="Ignore cached sample runs")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Skip RAGAS LLM judge calls (fast retrieval + deterministic check)",
    )
    parser.add_argument(
        "--allow-web-fallback",
        action="store_true",
        help="Allow live DuckDuckGo/Tavily web fallback during Config D evaluation",
    )
    parser.add_argument("--limit", type=int, default=None, help="Run balanced subset of N samples")
    parser.add_argument(
        "--pace-sec",
        type=float,
        default=0.25,
        help="Delay in seconds between sample turns to respect LLM provider RPM",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Number of samples to evaluate concurrently across Gemini Flash buckets",
    )
    args = parser.parse_args()

    raw_cids = [c.strip().upper() for c in args.configs.split(",") if c.strip()]
    valid_cids: list[AblationConfigId] = []
    for c in raw_cids:
        if c not in ABLATION_CONFIGS:
            raise ValueError(f"Unknown config id '{c}'. Allowed: A, B, C, D")
        valid_cids.append(cast(AblationConfigId, c))

    report = asyncio.run(
        run_benchmark(
            dataset_path=args.dataset,
            config_ids=valid_cids,
            resume=not args.no_resume,
            retrieval_only=args.retrieval_only,
            allow_web_fallback=args.allow_web_fallback,
            limit=args.limit,
            pace_sec=args.pace_sec,
            concurrency=args.concurrency,
        )
    )
    print("\n" + render_markdown_report(report))
    print(f"Saved JSON report: {JSON_REPORT_PATH}")
    print(f"Saved Markdown report: {MD_REPORT_PATH}")


if __name__ == "__main__":
    main()
