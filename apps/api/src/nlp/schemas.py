from typing import Literal

from pydantic import BaseModel, Field

SentimentLabel = Literal["negative", "neutral", "positive"]
EntityType = Literal["organization", "person", "location", "product_tech", "financial_metric"]


class SentimentPrediction(BaseModel):
    """Calibrated 3-class news sentiment output from ONNX INT8 XLM-RoBERTa."""

    label: SentimentLabel
    score: float = Field(ge=0.0, le=1.0)
    probabilities: dict[SentimentLabel, float]
    latency_ms: float = Field(default=0.0, ge=0.0)


class RawEntitySpan(BaseModel):
    """Raw span candidate decoded from GLiNER Multi-v2.1 before canonicalization."""

    text: str
    entity_type: EntityType
    confidence: float = Field(ge=0.0, le=1.0)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)


class ExtractedEntity(BaseModel):
    """Deduplicated and cross-lingually canonicalized entity ready for PostgreSQL & Qdrant."""

    mention_text: str = Field(min_length=1, max_length=160)
    canonical_name: str = Field(min_length=1, max_length=160)
    normalized_key: str = Field(min_length=1, max_length=160)
    entity_type: EntityType
    confidence: float = Field(ge=0.0, le=1.0)
    is_curated: bool = False
    char_start: int = Field(default=0, ge=0)
    char_end: int = Field(default=0, ge=0)


class HybridVectorEmbedding(BaseModel):
    """BGE-M3 dense 1024-d cosine vector paired with deduplicated sparse lexical weights."""

    dense: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]


class ChunkDraft(BaseModel):
    """Context-enriched semantic chunk prior to ONNX vectorization."""

    chunk_index: int = Field(ge=0)
    chunk_text: str = Field(min_length=1)
    contextualized_text: str = Field(min_length=1)
    token_count: int = Field(ge=1)


class EnrichedChunk(BaseModel):
    """Context-enriched semantic chunk with attached BGE-M3 hybrid vectors."""

    chunk_index: int = Field(ge=0)
    chunk_text: str = Field(min_length=1)
    contextualized_text: str = Field(min_length=1)
    token_count: int = Field(ge=1)
    embedding: HybridVectorEmbedding


class ArticleEnrichmentResult(BaseModel):
    """Complete Step P2.2 NLP enrichment output for a single news article."""

    sentiment: SentimentPrediction
    entities: list[ExtractedEntity]
    title_lead_dense_embedding: list[float]
    chunks: list[EnrichedChunk]
    timings_ms: dict[str, float] = Field(default_factory=dict)


class NLPModelStatus(BaseModel):
    """Runtime telemetry for an individual ONNX model session."""

    name: str
    loaded: bool
    model_path: str
    size_mb: float = 0.0
    quantized_int8: bool = True


class NLPServiceHealth(BaseModel):
    """Aggregated ONNX Runtime service readiness reported by /api/v1/system/health."""

    ready: bool
    intra_op_threads: int
    worker_concurrency: int
    models: dict[str, NLPModelStatus]


class RerankItem(BaseModel):
    """Cross-encoder relevance score from BAAI/bge-reranker-v2-m3 ONNX INT8."""

    index: int = Field(ge=0)
    score: float = Field(ge=0.0, le=1.0)
    text: str


class ClusteringBatchStats(BaseModel):
    """Telemetry for cross-lingual 72h event clustering and Qdrant cluster_id sync."""

    articles_processed: int = 0
    clusters_created: int = 0
    clusters_merged: int = 0
    vi_titles_promoted: int = 0
    qdrant_articles_synced: int = 0
    errors: dict[str, str] = Field(default_factory=dict)


class Gate2EvaluationReport(BaseModel):
    """Comprehensive empirical verification report for Phase 2 GATE 2."""

    sentiment_vi_macro_f1: float
    sentiment_en_macro_f1: float
    sentiment_max_int8_drop_pct: float
    sentiment_size_reduction_pct: float
    latency_p95_ms: dict[str, float]
    latency_p50_ms: dict[str, float]
    clustering_pairwise_precision: float
    clustering_pairwise_recall: float
    clustering_pairwise_f1: float
    clustering_live_articles: int
    clustering_live_clusters: int
    clustering_bilingual_clusters: int
    qdrant_cluster_sync_ok: bool
    reranker_dense_hit_rate_at_5: float
    reranker_onnx_hit_rate_at_5: float
    reranker_dense_mrr_at_10: float
    reranker_onnx_mrr_at_10: float
    reranker_mrr_gain_pct: float
    process_rss_mb: float
    gate_checks: dict[str, bool]
    all_gates_passed: bool
