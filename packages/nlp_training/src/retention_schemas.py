"""Pydantic v2 schemas for supervised bilingual news retention training & ONNX evaluation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RetentionTier = Literal["standard", "important", "high_value"]
RetentionModelKind = Literal["bge_hybrid_mlp", "xlmr_int8", "mdeberta_v3_int8"]

RETENTION_LABEL_TO_ID: dict[RetentionTier, int] = {
    "standard": 0,
    "important": 1,
    "high_value": 2,
}
RETENTION_ID_TO_LABEL: dict[int, RetentionTier] = {
    0: "standard",
    1: "important",
    2: "high_value",
}


class RetentionTrainingConfig(BaseModel):
    """Hyperparameters for supervised retention training on RTX 3050 4GB or CPU."""

    model_config = ConfigDict(extra="forbid")

    seed: int = 42
    n_folds: int = Field(default=5, ge=3, le=10)
    # BGE-M3 Hybrid MLP head params (regularized for N~470, D=1024+28)
    bge_hidden_dim: int = Field(default=64, ge=32, le=512)
    bge_feat_hidden_dim: int = Field(default=32, ge=16, le=128)
    bge_dropout: float = Field(default=0.45, ge=0.05, le=0.7)
    bge_lr: float = Field(default=1.2e-3, gt=0.0)
    bge_weight_decay: float = Field(default=0.12, ge=0.0)
    bge_epochs: int = Field(default=50, ge=5, le=120)
    bge_batch_size: int = Field(default=32, ge=8, le=128)
    # Transformer (XLM-R / mDeBERTa-v3) small-N 4GB-VRAM params
    transformer_max_length: int = Field(default=512, ge=128, le=512)
    transformer_freeze_layers: int = Field(default=6, ge=0, le=11)
    transformer_lr: float = Field(default=3.0e-5, gt=0.0)
    transformer_head_lr: float = Field(default=2.0e-4, gt=0.0)
    transformer_weight_decay: float = Field(default=0.05, ge=0.0)
    transformer_epochs: int = Field(default=6, ge=2, le=20)
    transformer_batch_size: int = Field(default=2, ge=1, le=16)
    transformer_grad_accum: int = Field(default=8, ge=1, le=32)
    ordinal_far_penalty: float = Field(default=2.2, ge=1.0, le=5.0)
    onnx_opset: int = Field(default=17, ge=14, le=19)


class RetentionCalibrationConfig(BaseModel):
    """Persisted runtime contract loaded alongside the exported ONNX retention bundle."""

    model_config = ConfigDict(extra="forbid")

    policy_version: str = Field(default="v4-onnx-01", min_length=1)
    model_kind: RetentionModelKind
    backbone_name: str = Field(min_length=1)
    feature_schema_version: str = Field(min_length=1)
    num_features: int = Field(ge=1)
    max_length: int = Field(default=512, ge=64, le=1024)
    temperature: float = Field(default=1.0, gt=0.05)
    p_keep_threshold: float = Field(default=0.50, ge=0.10, le=0.95)
    p_high_value_threshold: float = Field(default=0.50, ge=0.10, le=0.95)
    onnx_filename: str = Field(default="model_int8.onnx", min_length=1)
    onnx_sha256: str = Field(default="", min_length=0)
    oof_macro_f1: float = Field(default=0.0, ge=0.0, le=1.0)
    oof_strict_gates: int = Field(default=0, ge=0, le=7)


class RetentionRateBlock(BaseModel):
    num: int
    den: int
    val: float | None = None
    ci95: list[float] | None = None


class RetentionEvalMetrics(BaseModel):
    """Complete Spec 10 7-gate + ordinal safety + calibration metrics."""

    count: int
    strict_gates_passed: int
    gates: dict[str, bool]
    recall_gt_7d: RetentionRateBlock
    precision_gt_7d: RetentionRateBlock
    recall_30d: RetentionRateBlock
    duplicate_false_keep_rate: RetentionRateBlock
    single_source_recall: RetentionRateBlock
    single_source_recall_vi: RetentionRateBlock
    single_source_recall_en: RetentionRateBlock
    single_source_30d_recall: RetentionRateBlock
    single_source_routine_fpr: RetentionRateBlock
    catastrophic_hv_to_std: int
    false_std_to_hv: int
    exact_accuracy: float
    macro_f1: float
    macro_f1_vi: float
    macro_f1_en: float
    ece: float
    extra_retention_days: int
    avg_retention_days: float
    confusion_matrix: dict[str, dict[str, int]]


class RetentionCandidateReport(BaseModel):
    """5-Fold StratifiedGroupKFold OOF evaluation summary for one ONNX candidate."""

    candidate_name: str
    model_kind: RetentionModelKind
    backbone_name: str
    device_used: str
    train_seconds: float
    temperature: float
    p_keep_threshold: float
    p_high_value_threshold: float
    oof_metrics: RetentionEvalMetrics
    onnx_size_mb: float = 0.0
    cpu_p50_ms: float = 0.0
    cpu_p95_ms: float = 0.0
    fp32_to_int8_max_f1_drop_pct: float = 0.0
