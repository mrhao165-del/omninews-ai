import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _detect_monorepo_root() -> Path:
    """Resolve monorepo root safely both in local dev and flattened Docker containers."""
    resolved = Path(__file__).resolve()
    for parent in resolved.parents:
        if (parent / "packages").is_dir() or (parent / "evals").is_dir():
            return parent
    return resolved.parents[2] if len(resolved.parents) > 2 else resolved.parent


MONOREPO_ROOT = _detect_monorepo_root()
DEFAULT_ARTIFACTS_ROOT = MONOREPO_ROOT / "packages" / "nlp_training" / "artifacts"
_INSECURE_INGEST_PLACEHOLDERS = frozenset(
    {"dev-local-ingest-secret", "changeme", "secret", "password"}
)


def _default_intra_threads() -> int:
    env_omp = os.environ.get("OMP_NUM_THREADS", "").strip()
    if env_omp.isdigit() and int(env_omp) >= 1:
        return min(16, int(env_omp))
    physical_est = max(2, (os.cpu_count() or 4) // 2)
    return min(8, physical_est)


def _default_worker_concurrency() -> int:
    return 1 if _default_intra_threads() <= 2 else 2


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env files."""

    model_config = SettingsConfigDict(
        env_file=("../../.env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"

    database_url: str = Field(
        default="postgresql+asyncpg://omninews:omninews_dev@127.0.0.1:5432/omninews"
    )
    qdrant_url: str = Field(default="http://127.0.0.1:6333")
    qdrant_api_key: str = Field(default="")
    qdrant_collection: str = Field(default="omninews_chunks_v1")

    ingest_concurrency_global: int = Field(default=12, ge=1, le=50)
    ingest_concurrency_per_host: int = Field(default=1, ge=1, le=10)
    ingest_http_timeout_sec: float = Field(default=12.0, gt=1.0, le=60.0)
    ingest_min_content_chars: int = Field(default=400, ge=50, le=5000)
    ingest_max_content_chars: int = Field(default=60_000, ge=5000, le=200_000)
    ingest_min_word_count: int = Field(default=65, ge=10, le=500)
    ingest_min_sentences: int = Field(default=3, ge=1, le=20)
    ingest_max_article_age_days: int = Field(default=7, ge=1, le=365)
    news_retention_days: int = Field(default=7, ge=1, le=30)
    news_retention_batch_size: int = Field(default=100, ge=1, le=500)
    news_importance_scoring_enabled: bool = False
    news_intelligent_retention_enabled: bool = False
    news_archive_search_enabled: bool = False
    news_important_retention_days: int = Field(14, ge=8, le=30)
    news_high_value_retention_days: int = Field(30, ge=8, le=30)
    news_important_score_threshold: int = Field(60, ge=1, le=99)
    news_high_value_score_threshold: int = Field(80, ge=2, le=100)
    news_single_source_important_threshold: int = Field(default=60, ge=50, le=90)
    news_single_source_high_value_threshold: int = Field(default=80, ge=60, le=99)
    news_archive_max_per_cluster: int = Field(5, ge=2, le=5)
    news_retention_policy_version: str = Field("v1", min_length=1, max_length=40)
    news_retention_trial_mode: bool = True
    news_retention_shadow_mode: bool = Field(default=False)
    news_retention_shadow_log_path: str = Field(default="")
    news_retention_v3_llm_concurrency: int = Field(default=3, ge=1, le=10)
    news_retention_v3_cron_llm_enabled: bool = Field(default=False)
    news_retention_onnx_model_dir: str = Field(
        default=str(DEFAULT_ARTIFACTS_ROOT / "retention_onnx_int8")
    )
    news_retention_onnx_hf_repo: str = Field(default="")
    news_retention_onnx_revision: str = Field(default="")
    news_retention_v4_cron_inference_enabled: bool = Field(default=False)
    news_retention_delete_enabled: bool = Field(default=False)
    ingest_enforce_freshness: bool | None = Field(default=None)
    ingest_max_response_bytes: int = Field(default=2_097_152, ge=131_072, le=10_485_760)
    ingest_near_dup_hamming_max: int = Field(default=6, ge=0, le=16)
    ingest_secret: str = Field(default="")

    auto_ingest_enabled: bool | None = Field(default=None)
    auto_ingest_interval_minutes: int = Field(default=15, ge=1, le=720)
    auto_ingest_startup_delay_sec: int = Field(default=15, ge=0, le=300)
    auto_ingest_max_per_source: int = Field(default=12, ge=1, le=50)
    auto_ingest_max_new_articles: int = Field(default=10, ge=1, le=50)
    auto_ingest_timeout_sec: float = Field(default=240.0, ge=30.0, le=900.0)
    modal_cron_ingest_enabled: bool = Field(default=False)

    # Multilingual ONNX Runtime NLP Configuration (Phase 2)
    nlp_sentiment_model_dir: str = Field(default=str(DEFAULT_ARTIFACTS_ROOT / "onnx_int8"))
    nlp_gliner_model_dir: str = Field(default=str(DEFAULT_ARTIFACTS_ROOT / "gliner_int8"))
    nlp_bge_m3_model_dir: str = Field(default=str(DEFAULT_ARTIFACTS_ROOT / "bge_m3_int8"))
    nlp_reranker_model_dir: str = Field(default=str(DEFAULT_ARTIFACTS_ROOT / "reranker_int8"))
    nlp_sentiment_hf_repo: str = Field(
        default="omninews-ai/xlm-roberta-bilingual-news-sentiment-onnx"
    )
    nlp_gliner_hf_repo: str = Field(default="onnx-community/gliner_multi-v2.1")
    nlp_bge_m3_hf_repo: str = Field(default="BAAI/bge-m3")
    nlp_reranker_hf_repo: str = Field(default="BAAI/bge-reranker-v2-m3")
    nlp_intra_op_threads: int = Field(default_factory=_default_intra_threads, ge=1, le=16)
    nlp_worker_concurrency: int = Field(default_factory=_default_worker_concurrency, ge=1, le=8)
    nlp_gliner_threshold: float = Field(default=0.40, ge=0.1, le=0.95)
    nlp_gliner_max_words: int = Field(default=50, ge=24, le=280)
    nlp_sentiment_max_length: int = Field(default=384, ge=64, le=512)
    nlp_bge_max_length: int = Field(default=512, ge=128, le=1024)
    nlp_reranker_max_length: int = Field(default=320, ge=128, le=1024)
    nlp_chunk_target_tokens: int = Field(default=380, ge=64, le=480)
    nlp_chunk_max_tokens: int = Field(default=450, ge=96, le=500)
    nlp_chunk_overlap_tokens: int = Field(default=60, ge=0, le=150)
    nlp_enrich_on_ingest: bool | None = Field(default=None)
    nlp_preload_on_startup: bool = Field(default=False)

    # Cross-Lingual Event Clustering Configuration (Step P2.3)
    clustering_window_hours: float = Field(default=72.0, gt=1.0, le=720.0)
    clustering_max_span_hours: float = Field(default=108.0, gt=1.0, le=720.0)
    clustering_time_decay_tau_hours: float = Field(default=36.0, gt=1.0, le=720.0)
    clustering_score_threshold: float = Field(default=0.78, gt=0.3, lt=1.0)
    clustering_min_cosine_floor: float = Field(default=0.68, gt=0.2, lt=1.0)
    clustering_zero_entity_min_cosine: float = Field(default=0.75, gt=0.3, lt=1.0)
    clustering_cluster_on_ingest: bool | None = Field(default=None)

    # Hybrid Retrieval & SQL Analytics Configuration (Phase 3 - Step P3.1)
    retrieval_rrf_per_branch_limit: int = Field(default=20, ge=5, le=100)
    retrieval_rrf_top_k: int = Field(default=24, ge=5, le=100)
    retrieval_rerank_pool_size: int = Field(default=8, ge=4, le=40)
    retrieval_rerank_top_n: int = Field(default=6, ge=1, le=20)
    retrieval_max_chunks_per_article: int = Field(default=2, ge=1, le=5)
    retrieval_min_rerank_score: float = Field(default=0.001, ge=0.0, le=1.0)
    retrieval_rerank_max_tokens: int = Field(default=144, ge=64, le=512)
    retrieval_rerank_max_chars: int = Field(default=420, ge=160, le=4000)
    analytics_max_days_back: int = Field(default=7, ge=1, le=90)

    # Multi-LLM Fallback & LangGraph Agent Configuration (Phase 3 - Step P3.2)
    gemini_api_key: str = Field(default="")
    gemini_api_key_2: str = Field(default="")
    gemini_fast_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_synth_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_backup_models: list[str] = Field(
        default_factory=lambda: [
            "gemini-3.1-flash-lite",
            "gemini-3.1-flash-lite-preview",
            "gemini-flash-lite-latest",
            "gemma-4-26b-a4b-it",
        ]
    )
    gemini_thinking_level: Literal["minimal", "low", "medium", "high"] = Field(default="minimal")
    gemini_thinking_budget: int = Field(default=0, ge=0, le=8192)
    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="openai/gpt-oss-120b")
    openrouter_api_key: str = Field(default="")
    openrouter_model: str = Field(default="qwen/qwen-2.5-72b-instruct")
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1")
    ollama_base_url: str = Field(default="")
    ollama_model: str = Field(default="qwen2.5:7b")
    tavily_api_key: str = Field(default="")
    langsmith_api_key: str = Field(default="")
    langsmith_project: str = Field(default="omninews-ai")
    llm_json_timeout_sec: float = Field(default=15.0, gt=1.0, le=60.0)
    llm_synth_timeout_sec: float = Field(default=30.0, gt=2.0, le=120.0)
    llm_max_retries: int = Field(default=1, ge=0, le=3)
    llm_rate_limit_cooldown_sec: float = Field(default=30.0, ge=1.0, le=300.0)
    llm_transient_cooldown_sec: float = Field(default=5.0, ge=1.0, le=60.0)
    agent_max_loops: int = Field(default=2, ge=1, le=3)
    agent_grader_high_conf_threshold: float = Field(default=0.72, ge=0.0, le=1.01)
    agent_web_fallback_timeout_sec: float = Field(default=8.0, gt=1.0, le=30.0)
    agent_web_fallback_max_results: int = Field(default=4, ge=1, le=10)
    agent_history_max_turns: int = Field(default=4, ge=0, le=10)

    # FastAPI REST & SSE Streaming Configuration (Phase 3 - Step P3.3)
    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )
    api_chat_rate_limit: str = Field(default="15/minute")
    api_compare_rate_limit: str = Field(default="10/minute")
    api_rate_limit_enabled: bool | None = Field(default=None)
    api_sse_ping_seconds: int = Field(default=15, ge=5, le=60)
    api_trust_proxy_headers: bool = Field(default=True)
    api_enable_eval_endpoints: bool | None = Field(default=None)
    db_disable_prepared_statements: bool | None = Field(default=None)

    @property
    def effective_ingest_secret(self) -> str:
        """Fail closed when ingest_secret is empty or uses a public dev placeholder off-dev."""
        cleaned = self.ingest_secret.strip()
        if not cleaned:
            return ""
        if self.app_env != "development" and cleaned.lower() in _INSECURE_INGEST_PLACEHOLDERS:
            return ""
        return cleaned

    @property
    def should_enforce_rate_limit(self) -> bool:
        """Enable IP rate limiting outside isolated unit tests unless explicitly overridden."""
        if self.api_rate_limit_enabled is not None:
            return self.api_rate_limit_enabled
        return self.app_env != "test"

    @property
    def should_cluster_on_ingest(self) -> bool:
        """Enable automatic event clustering on ingest whenever enrichment is active."""
        if self.clustering_cluster_on_ingest is not None:
            return self.clustering_cluster_on_ingest
        return self.should_enrich_on_ingest

    @property
    def should_enrich_on_ingest(self) -> bool:
        """Enable automatic NLP + Qdrant enrichment outside isolated unit tests."""
        if self.nlp_enrich_on_ingest is not None:
            return self.nlp_enrich_on_ingest
        return self.app_env != "test"

    @property
    def should_run_auto_ingest(self) -> bool:
        """Enable periodic background ingestion scheduler outside isolated unit tests."""
        if self.auto_ingest_enabled is not None:
            return self.auto_ingest_enabled
        return self.app_env != "test"

    @property
    def should_enforce_freshness(self) -> bool:
        """Enforce max article age window outside deterministic historical unit tests."""
        if self.ingest_enforce_freshness is not None:
            return self.ingest_enforce_freshness
        return self.app_env != "test"

    @property
    def should_disable_prepared_statements(self) -> bool:
        """Disable asyncpg prepared statements automatically on PgBouncer/Supabase poolers."""
        if self.db_disable_prepared_statements is not None:
            return self.db_disable_prepared_statements
        url_lower = self.database_url.lower()
        return "pooler.supabase.com" in url_lower or ":6543/" in url_lower

    @property
    def should_expose_eval_endpoints(self) -> bool:
        """Hide evaluation/benchmark routes from deployed production environments."""
        if self.api_enable_eval_endpoints is not None:
            return self.api_enable_eval_endpoints
        return self.app_env != "production"


@lru_cache
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
