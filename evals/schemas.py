"""Strict Pydantic v2 schemas for Golden Dataset, Ablation Runs, and RAGAS Benchmark Reports."""

from typing import Literal

from pydantic import BaseModel, Field

GoldenCategory = Literal[
    "vi_domestic",
    "en_only_to_vi_answer",
    "cross_lingual_synthesis",
    "temporal_and_trend",
    "adversarial_and_oos",
]
AblationConfigId = Literal["A", "B", "C", "D"]
LangCode = Literal["vi", "en"]


class GoldenSample(BaseModel):
    """Single standardized cross-lingual evaluation example in golden_bilingual_qa.jsonl."""

    id: str = Field(..., min_length=3, max_length=64)
    category: GoldenCategory
    question_vi: str = Field(..., min_length=6, max_length=600)
    ground_truth_vi: str = Field(..., min_length=10, max_length=2500)
    expected_source_langs: list[LangCode] = Field(default_factory=list)
    gold_article_urls: list[str] = Field(default_factory=list)
    reference_time_iso: str = Field(default="2026-11-27T18:00:00Z")
    expected_refusal: bool = Field(default=False)
    expected_sql_stats: bool = Field(default=False)
    notes: str = Field(default="")


class SampleRunRecord(BaseModel):
    """Cached execution + RAGAS + deterministic scoring output for one (config, sample_id) pair."""

    config_id: AblationConfigId
    sample_id: str
    category: GoldenCategory
    question_vi: str
    answer_vi: str
    retrieved_urls: list[str] = Field(default_factory=list)
    retrieved_langs: list[str] = Field(default_factory=list)
    retrieved_contexts: list[str] = Field(default_factory=list)
    sql_stats_present: bool = False
    loop_count: int = 0
    web_fallback_used: bool = False
    llm_provider_used: str = "none"
    latency_ms: float = 0.0
    # Deterministic metrics
    hit_at_6: float | None = None
    mrr_at_10: float | None = None
    vietnamese_compliance_ok: bool = False
    valid_citation_rate: float = 0.0
    unauthorized_links_removed: int = 0
    prompt_leak_detected: bool = False
    refusal_accuracy: float | None = None
    # RAGAS LLM-as-a-Judge metrics (None for adversarial_and_oos)
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    judge_errors: list[str] = Field(default_factory=list)


class CategoryBreakdown(BaseModel):
    """Per-category summary inside an AblationConfigSummary."""

    category: GoldenCategory
    count: int
    hit_rate_at_6: float | None = None
    mrr_at_10: float | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    refusal_accuracy: float | None = None
    vietnamese_compliance_rate: float = 0.0
    valid_citation_rate: float = 0.0
    p50_latency_ms: float = 0.0


class AblationConfigSummary(BaseModel):
    """Aggregate benchmark table row for one of Config A, B, C, or D."""

    config_id: AblationConfigId
    label: str
    retrieval_mode: str
    enable_corrective_loop: bool
    samples_evaluated: int
    in_scope_count: int
    oos_count: int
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
    judge_error_count: int = 0
    by_category: list[CategoryBreakdown] = Field(default_factory=list)


class Gate5ChecklistResult(BaseModel):
    """Automated pass/fail verdict against GATE 5 thresholds in 01_ROADMAP_AND_GATES.md."""

    faithfulness_pass: bool
    answer_relevancy_pass: bool
    context_precision_pass: bool
    vietnamese_compliance_pass: bool
    valid_citation_pass: bool
    ablation_gain_pct: float
    ablation_gain_pass: bool
    overall_pass: bool


class AblationBenchmarkReport(BaseModel):
    """Full machine-readable benchmark artifact stored in evals/reports/benchmark_results.json."""

    generated_at_utc: str
    dataset_path: str
    total_samples: int
    reference_time_iso: str
    judge_backend: str
    embeddings_backend: str
    configs: list[AblationConfigSummary]
    gate5: Gate5ChecklistResult
