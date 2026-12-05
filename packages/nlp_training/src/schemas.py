from typing import Any, Literal

from pydantic import BaseModel, Field

SentimentLabel = Literal["negative", "neutral", "positive"]

LABEL_TO_ID: dict[SentimentLabel, int] = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
}

ID_TO_LABEL: dict[int, SentimentLabel] = {
    0: "negative",
    1: "neutral",
    2: "positive",
}


class SentimentSample(BaseModel):
    """Normalized bilingual news sentiment training/evaluation example."""

    text: str = Field(min_length=5)
    label_id: int = Field(ge=0, le=2)
    label_name: SentimentLabel
    lang: Literal["vi", "en"]
    source_dataset: str
    split: Literal["train", "validation", "test"]


class TrainingConfig(BaseModel):
    """Configuration for multilingual news sentiment fine-tuning and ONNX quantization."""

    backbone_model: str = "FacebookAI/xlm-roberta-base"
    max_length: int = Field(default=384, ge=64, le=512)
    learning_rate: float = Field(default=3e-5, gt=0.0)
    llrd_factor: float = Field(default=0.92, gt=0.5, le=1.0)
    embedding_learning_rate: float = Field(default=1.5e-2, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    label_smoothing: float = Field(default=0.04, ge=0.0, le=0.2)
    multi_sample_dropout_count: int = Field(default=5, ge=1, le=8)
    use_class_weights: bool = False
    train_batch_size: int = Field(default=4, ge=1, le=64)
    eval_batch_size: int = Field(default=32, ge=1, le=128)
    grad_accum_steps: int = Field(default=4, ge=1, le=16)
    epochs: int = Field(default=5, ge=1, le=15)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=0.5)
    fp16: bool = True
    unfreeze_all_params: bool = True
    onnx_opset: int = 17
    cpu_benchmark_threads: int = 4
    seed: int = 42


class SplitMetrics(BaseModel):
    """Classification metrics for a language or overall split."""

    sample_count: int
    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class_f1: dict[str, float]
    confusion_matrix: list[list[int]]


class LatencyBenchmark(BaseModel):
    """Single-document CPU inference latency distribution in milliseconds."""

    num_docs: int
    intra_op_threads: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float


class P21EvaluationReport(BaseModel):
    """Complete empirical & forensic verification report for Phase 2 Step P2.1."""

    backbone_model: str
    device_trained_on: str
    training_duration_seconds: float
    trainable_params_pct: float
    calibration_temperature: float
    train_samples_vi: int
    train_samples_en: int
    val_samples: int
    test_samples_vi: int
    test_samples_en: int
    alnum_leakage_count: int
    shared_article_groups_count: int
    near_dup_leakage_count_gte_0_75: int
    max_train_test_tfidf_sim: float
    ece_int8: float
    pct_conf_gt_0_999: float
    pytorch_vi: SplitMetrics
    pytorch_en: SplitMetrics
    pytorch_overall: SplitMetrics
    onnx_int8_vi: SplitMetrics
    onnx_int8_en: SplitMetrics
    onnx_int8_overall: SplitMetrics
    f1_drop_vi_pct: float
    f1_drop_en_pct: float
    f1_drop_overall_pct: float
    mean_abs_prob_diff: float
    onnx_fp32_size_mb: float
    onnx_int8_size_mb: float
    size_reduction_pct: float
    cpu_latency_fp32: LatencyBenchmark
    cpu_latency_int8: LatencyBenchmark
    cpu_latency_int8_2threads: LatencyBenchmark
    qualitative_predictions: list[dict[str, Any]]
    gate_checks: dict[str, bool]
    all_gates_passed: bool
