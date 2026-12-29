import { z } from "zod";

export const SentimentLabelSchema = z.enum(["negative", "neutral", "positive"]);
export type SentimentLabel = z.infer<typeof SentimentLabelSchema>;

export const LangCodeSchema = z.enum(["vi", "en"]);
export type LangCode = z.infer<typeof LangCodeSchema>;

export const TopicSlugSchema = z.enum([
  "tech_ai",
  "finance_macro",
  "business",
  "world",
]);
export type TopicSlug = z.infer<typeof TopicSlugSchema>;

export const RetrievalModeSchema = z.enum([
  "naive_dense",
  "bilingual_hybrid_rrf",
  "full_hybrid_rerank",
]);
export type RetrievalMode = z.infer<typeof RetrievalModeSchema>;

export const QueryIntentSchema = z.enum([
  "news_qa",
  "cross_source_comparison",
  "trend_analytics",
  "out_of_scope",
]);
export type QueryIntent = z.infer<typeof QueryIntentSchema>;

export const SearchFiltersSchema = z.object({
  time_window_hours: z.number().int().nullable().default(168),
  topics: z.array(TopicSlugSchema).default([]),
  entities_normalized: z.array(z.string()).default([]),
  sentiment_filter: SentimentLabelSchema.nullable().default(null),
  cluster_id: z.string().nullable().default(null),
  langs: z.array(LangCodeSchema).default([]),
});
export type SearchFilters = z.infer<typeof SearchFiltersSchema>;

export const QueryPlanSchema = z.object({
  intent: QueryIntentSchema,
  query_vi: z.string(),
  query_en: z.string().default(""),
  filters: SearchFiltersSchema.default({
    time_window_hours: 168,
    topics: [],
    entities_normalized: [],
    sentiment_filter: null,
    cluster_id: null,
    langs: [],
  }),
  needs_sql_stats: z.boolean().default(false),
});
export type QueryPlan = z.infer<typeof QueryPlanSchema>;

export const RetrievedSourceSchema = z.object({
  citation_id: z.number().int().min(1),
  article_id: z.string(),
  cluster_id: z.string().nullable().default(null),
  chunk_index: z.number().int().min(0).default(0),
  lang: LangCodeSchema,
  source_slug: z.string().default("unknown"),
  source_name: z.string(),
  title: z.string(),
  url: z.string(),
  published_at: z.string(),
  topic: z.string().default("world"),
  sentiment_label: SentimentLabelSchema.default("neutral"),
  rerank_score: z.number(),
  rrf_score: z.number().default(0),
  excerpt: z.string(),
  origin: z.enum(["local_qdrant", "web_fallback"]).default("local_qdrant"),
});
export type RetrievedSource = z.infer<typeof RetrievedSourceSchema>;

export const RetrievalTelemetrySchema = z.object({
  mode: RetrievalModeSchema,
  filter_applied_strictly: z.boolean().default(true),
  resolved_entity_keys: z.array(z.string()).default([]),
  vi_branch_hits: z.number().int().default(0),
  en_branch_hits: z.number().int().default(0),
  fused_candidates: z.number().int().default(0),
  vi_candidates: z.number().int().default(0),
  en_candidates: z.number().int().default(0),
  selected_count: z.number().int().default(0),
  vi_selected: z.number().int().default(0),
  en_selected: z.number().int().default(0),
  embed_ms: z.number().default(0),
  qdrant_rrf_ms: z.number().default(0),
  rerank_ms: z.number().default(0),
  total_ms: z.number().default(0),
});
export type RetrievalTelemetry = z.infer<typeof RetrievalTelemetrySchema>;

export const ValidationReportSchema = z.object({
  verification_passed: z.boolean(),
  vietnamese_compliance_ok: z.boolean(),
  vietnamese_diacritic_ratio: z.number(),
  valid_citations: z.array(z.number().int()).default([]),
  invalid_citations_removed: z.array(z.number().int()).default([]),
  valid_citation_rate: z.number().default(1),
  unauthorized_links_removed: z.number().int().default(0),
  prompt_leak_detected: z.boolean().default(false),
  warnings: z.array(z.string()).default([]),
  sanitized_answer_vi: z.string().default(""),
});
export type ValidationReport = z.infer<typeof ValidationReportSchema>;

export const AgentStepEventSchema = z.object({
  type: z.literal("agent_step"),
  node: z.string(),
  status: z.enum(["started", "completed"]),
  duration_ms: z.number().default(0),
  detail: z.record(z.string(), z.unknown()).default({}),
});
export type AgentStepEvent = z.infer<typeof AgentStepEventSchema>;

export const SourcesSelectedEventSchema = z.object({
  type: z.literal("sources_selected"),
  sources: z.array(RetrievedSourceSchema),
});
export type SourcesSelectedEvent = z.infer<typeof SourcesSelectedEventSchema>;

export const TokenDeltaEventSchema = z.object({
  type: z.literal("token_delta"),
  delta: z.string(),
});
export type TokenDeltaEvent = z.infer<typeof TokenDeltaEventSchema>;

export const VerificationReportEventSchema = z.object({
  type: z.literal("verification_report"),
  report: ValidationReportSchema,
});
export type VerificationReportEvent = z.infer<
  typeof VerificationReportEventSchema
>;

export const DoneEventSchema = z.object({
  type: z.literal("done"),
  thread_id: z.string(),
  total_latency_ms: z.number(),
  ttft_ms: z.number(),
  loop_count: z.number().int().default(0),
  llm_provider_used: z.string().default("none"),
  verification_passed: z.boolean().default(false),
  final_answer_vi: z.string().default(""),
  step_timings_ms: z.record(z.string(), z.number()).default({}),
});
export type DoneEvent = z.infer<typeof DoneEventSchema>;

export const ErrorEventSchema = z.object({
  type: z.literal("error"),
  code: z.string(),
  message: z.string(),
});
export type ErrorEvent = z.infer<typeof ErrorEventSchema>;

export const ChatSSEEventSchema = z.discriminatedUnion("type", [
  AgentStepEventSchema,
  SourcesSelectedEventSchema,
  TokenDeltaEventSchema,
  VerificationReportEventSchema,
  DoneEventSchema,
  ErrorEventSchema,
]);
export type ChatSSEEvent = z.infer<typeof ChatSSEEventSchema>;

export const ThreadMessageItemSchema = z.object({
  role: z.enum(["user", "assistant"]),
  content: z.string(),
});
export type ThreadMessageItem = z.infer<typeof ThreadMessageItemSchema>;

export const ThreadHistoryResponseSchema = z.object({
  thread_id: z.string(),
  messages: z.array(ThreadMessageItemSchema).default([]),
  last_sources: z.array(RetrievedSourceSchema).default([]),
  last_verification_passed: z.boolean().nullable().default(null),
});
export type ThreadHistoryResponse = z.infer<typeof ThreadHistoryResponseSchema>;

export const EventEntityBadgeSchema = z.object({
  normalized_key: z.string(),
  canonical_name: z.string(),
  entity_type: z.string(),
});
export type EventEntityBadge = z.infer<typeof EventEntityBadgeSchema>;

export const EventSourcePreviewSchema = z.object({
  source_name: z.string(),
  lang: LangCodeSchema,
});
export type EventSourcePreview = z.infer<typeof EventSourcePreviewSchema>;

export const LangCoverageSchema = z.enum(["bilingual", "vi_only", "en_only"]);
export type LangCoverage = z.infer<typeof LangCoverageSchema>;

export const EventClusterSummarySchema = z.object({
  cluster_id: z.string(),
  canonical_title_vi: z.string(),
  summary_vi: z.string().nullable().default(null),
  primary_topic: z.string(),
  first_seen_at: z.string(),
  last_updated_at: z.string(),
  vi_article_count: z.number().int(),
  en_article_count: z.number().int(),
  total_articles: z.number().int(),
  lang_coverage: LangCoverageSchema,
  sentiment_pos_count: z.number().int(),
  sentiment_neu_count: z.number().int(),
  sentiment_neg_count: z.number().int(),
  sources: z.array(EventSourcePreviewSchema).default([]),
  top_entities: z.array(EventEntityBadgeSchema).default([]),
});
export type EventClusterSummary = z.infer<typeof EventClusterSummarySchema>;

export const FeedViewModeSchema = z.enum(["articles", "events"]);
export type FeedViewMode = z.infer<typeof FeedViewModeSchema>;

export const ArticleFeedItemSchema = z.object({
  id: z.string(),
  title: z.string(),
  lead_excerpt: z.string().nullable().default(null),
  canonical_url: z.string(),
  source_name: z.string(),
  lang: LangCodeSchema,
  published_at: z.string(),
  topic: z.string(),
  sentiment_label: SentimentLabelSchema,
  cluster_id: z.string().nullable().default(null),
});
export type ArticleFeedItem = z.infer<typeof ArticleFeedItemSchema>;

export const ArticleListResponseSchema = z.object({
  items: z.array(ArticleFeedItemSchema).default([]),
  total: z.number().int(),
  page: z.number().int(),
  page_size: z.number().int(),
  has_next: z.boolean(),
});
export type ArticleListResponse = z.infer<typeof ArticleListResponseSchema>;

export const EventListResponseSchema = z.object({
  items: z.array(EventClusterSummarySchema).default([]),
  total: z.number().int(),
  page: z.number().int(),
  page_size: z.number().int(),
  has_next: z.boolean(),
});
export type EventListResponse = z.infer<typeof EventListResponseSchema>;

export const EventArticleItemSchema = z.object({
  article_id: z.string(),
  source_slug: z.string(),
  source_name: z.string(),
  lang: LangCodeSchema,
  title: z.string(),
  url: z.string(),
  author: z.string().nullable().default(null),
  published_at: z.string(),
  topic: z.string(),
  sentiment_label: SentimentLabelSchema,
  sentiment_score: z.number(),
  lead_excerpt: z.string().nullable().default(null),
  entities: z.array(EventEntityBadgeSchema).default([]),
});
export type EventArticleItem = z.infer<typeof EventArticleItemSchema>;

export const LangSentimentBreakdownSchema = z.object({
  lang: LangCodeSchema,
  total_articles: z.number().int().default(0),
  positive_count: z.number().int().default(0),
  neutral_count: z.number().int().default(0),
  negative_count: z.number().int().default(0),
  positive_pct: z.number().default(0),
  neutral_pct: z.number().default(0),
  negative_pct: z.number().default(0),
});
export type LangSentimentBreakdown = z.infer<
  typeof LangSentimentBreakdownSchema
>;

export const EventComparisonSummarySchema = z.object({
  vi_breakdown: LangSentimentBreakdownSchema,
  en_breakdown: LangSentimentBreakdownSchema,
  sentiment_divergence_pct: z.number(),
  earliest_lang: LangCodeSchema.nullable().default(null),
  earliest_source: z.string().nullable().default(null),
  lag_minutes_between_en_and_vi: z.number().nullable().default(null),
  shared_entities: z.array(EventEntityBadgeSchema).default([]),
});
export type EventComparisonSummary = z.infer<
  typeof EventComparisonSummarySchema
>;

export const EventClusterDetailResponseSchema = z.object({
  cluster: EventClusterSummarySchema,
  articles: z.array(EventArticleItemSchema).default([]),
  comparison: EventComparisonSummarySchema,
});
export type EventClusterDetailResponse = z.infer<
  typeof EventClusterDetailResponseSchema
>;

export const HourlySentimentBucketSchema = z.object({
  hour_utc: z.string(),
  total_articles: z.number().int().default(0),
  vi_articles: z.number().int().default(0),
  en_articles: z.number().int().default(0),
  positive_count: z.number().int().default(0),
  neutral_count: z.number().int().default(0),
  negative_count: z.number().int().default(0),
});
export type HourlySentimentBucket = z.infer<typeof HourlySentimentBucketSchema>;

export const DailyVolumeBucketSchema = z.object({
  date_utc: z.string(),
  total_articles: z.number().int().default(0),
  vi_articles: z.number().int().default(0),
  en_articles: z.number().int().default(0),
  positive_count: z.number().int().default(0),
  neutral_count: z.number().int().default(0),
  negative_count: z.number().int().default(0),
});
export type DailyVolumeBucket = z.infer<typeof DailyVolumeBucketSchema>;

export const HotEntityStatSchema = z.object({
  normalized_key: z.string(),
  canonical_name: z.string(),
  entity_type: z.string(),
  article_count: z.number().int(),
  vi_count: z.number().int(),
  en_count: z.number().int(),
  dominant_sentiment: SentimentLabelSchema,
});
export type HotEntityStat = z.infer<typeof HotEntityStatSchema>;

export const ClusterSpotlightSchema = z.object({
  cluster_id: z.string(),
  canonical_title_vi: z.string(),
  primary_topic: z.string(),
  vi_article_count: z.number().int(),
  en_article_count: z.number().int(),
  total_articles: z.number().int(),
  last_updated_at: z.string(),
});
export type ClusterSpotlight = z.infer<typeof ClusterSpotlightSchema>;

export const PulseAnalyticsResponseSchema = z.object({
  window_hours: z.number().int(),
  window_days: z.number().int(),
  cutoff_utc: z.string(),
  reference_utc: z.string(),
  resolved_entity_keys: z.array(z.string()).default([]),
  total_articles: z.number().int().default(0),
  fastest_growing_topic: z.string().nullable().default(null),
  vi_breakdown: LangSentimentBreakdownSchema,
  en_breakdown: LangSentimentBreakdownSchema,
  sentiment_divergence_pct: z.number().default(0),
  hourly_series: z.array(HourlySentimentBucketSchema).default([]),
  daily_series: z.array(DailyVolumeBucketSchema).default([]),
  top_entities: z.array(HotEntityStatSchema).default([]),
  top_clusters: z.array(ClusterSpotlightSchema).default([]),
  duration_ms: z.number().default(0),
  summary_markdown_vi: z.string().default(""),
});
export type PulseAnalyticsResponse = z.infer<
  typeof PulseAnalyticsResponseSchema
>;

export const EvalPipelineRunSchema = z.object({
  pipeline: z.enum(["naive", "agentic"]),
  retrieval_mode: RetrievalModeSchema,
  enable_corrective_loop: z.boolean(),
  answer_vi: z.string(),
  sources: z.array(RetrievedSourceSchema).default([]),
  query_plan: QueryPlanSchema.nullable().default(null),
  step_timings_ms: z.record(z.string(), z.number()).default({}),
  retrieval_telemetry: RetrievalTelemetrySchema.nullable().default(null),
  synthesis_ttft_ms: z.number().nullable().default(null),
  total_latency_ms: z.number(),
  loop_count: z.number().int().default(0),
  web_fallback_used: z.boolean().default(false),
  llm_provider_used: z.string().default("none"),
  validation_report: ValidationReportSchema.nullable().default(null),
});
export type EvalPipelineRun = z.infer<typeof EvalPipelineRunSchema>;

export const EvalCompareDeltaSchema = z.object({
  en_sources_delta: z.number().int(),
  total_sources_delta: z.number().int(),
  citation_rate_delta: z.number(),
  latency_delta_ms: z.number(),
  agentic_used_corrective_loop: z.boolean(),
});
export type EvalCompareDelta = z.infer<typeof EvalCompareDeltaSchema>;

export const EvalCompareResponseSchema = z.object({
  question: z.string(),
  naive: EvalPipelineRunSchema,
  agentic: EvalPipelineRunSchema,
  delta_summary: EvalCompareDeltaSchema,
});
export type EvalCompareResponse = z.infer<typeof EvalCompareResponseSchema>;

export const EvalBenchmarkConfigRowSchema = z.object({
  config_id: z.enum(["A", "B", "C", "D"]),
  label: z.string(),
  retrieval_mode: z.string(),
  enable_corrective_loop: z.boolean(),
  samples_evaluated: z.number().int(),
  hit_rate_at_6: z.number(),
  mrr_at_10: z.number(),
  faithfulness: z.number(),
  answer_relevancy: z.number(),
  context_precision: z.number(),
  refusal_accuracy: z.number(),
  vietnamese_compliance_rate: z.number(),
  valid_citation_rate: z.number(),
  composite_score: z.number(),
  p50_latency_ms: z.number(),
  p95_latency_ms: z.number(),
});
export type EvalBenchmarkConfigRow = z.infer<
  typeof EvalBenchmarkConfigRowSchema
>;

export const EvalGate5SummarySchema = z.object({
  faithfulness_pass: z.boolean(),
  answer_relevancy_pass: z.boolean(),
  context_precision_pass: z.boolean(),
  vietnamese_compliance_pass: z.boolean(),
  valid_citation_pass: z.boolean(),
  ablation_gain_pct: z.number(),
  ablation_gain_pass: z.boolean(),
  overall_pass: z.boolean(),
});
export type EvalGate5Summary = z.infer<typeof EvalGate5SummarySchema>;

export const EvalBenchmarkResponseSchema = z.object({
  available: z.boolean().default(false),
  generated_at_utc: z.string().nullable().default(null),
  total_samples: z.number().int().default(0),
  reference_time_iso: z.string().nullable().default(null),
  judge_backend: z.string().nullable().default(null),
  embeddings_backend: z.string().nullable().default(null),
  configs: z.array(EvalBenchmarkConfigRowSchema).default([]),
  gate5: EvalGate5SummarySchema.nullable().default(null),
  security_redteam_total: z.number().int().default(22),
  security_redteam_blocked: z.number().int().default(22),
});
export type EvalBenchmarkResponse = z.infer<typeof EvalBenchmarkResponseSchema>;

export const QdrantHealthInfoSchema = z.object({
  exists: z.boolean(),
  collection_name: z.string(),
  status: z.string(),
  vectors: z.array(z.string()).default([]),
  sparse_vectors: z.array(z.string()).default([]),
  payload_indexes: z.array(z.string()).default([]),
  payload_index_types: z.record(z.string(), z.string()).default({}),
  points_count: z.number().int(),
});
export type QdrantHealthInfo = z.infer<typeof QdrantHealthInfoSchema>;

export const NLPModelStatusSchema = z.object({
  name: z.string(),
  loaded: z.boolean(),
  model_path: z.string(),
  size_mb: z.number().default(0),
  quantized_int8: z.boolean().default(true),
});
export type NLPModelStatus = z.infer<typeof NLPModelStatusSchema>;

export const NLPServiceHealthSchema = z.object({
  ready: z.boolean(),
  intra_op_threads: z.number().int(),
  worker_concurrency: z.number().int(),
  models: z.record(z.string(), NLPModelStatusSchema),
});
export type NLPServiceHealth = z.infer<typeof NLPServiceHealthSchema>;

export const LastIngestionInfoSchema = z.object({
  run_id: z.string(),
  status: z.string(),
  articles_inserted: z.number().int(),
  rejected_short_or_invalid: z.number().int().default(0),
  rejection_reasons: z.record(z.string(), z.number().int()).default({}),
  parse_success_rate: z.number(),
  started_at: z.string(),
});
export type LastIngestionInfo = z.infer<typeof LastIngestionInfoSchema>;

export const AutoIngestStatusSchema = z.object({
  enabled: z.boolean().default(false),
  running: z.boolean().default(false),
  interval_minutes: z.number().int().default(15),
  next_run_at: z.string().nullable().default(null),
  last_run_at: z.string().nullable().default(null),
  last_run_id: z.string().nullable().default(null),
  last_status: z.string().nullable().default(null),
  last_inserted: z.number().int().default(0),
  last_rejected: z.number().int().default(0),
  last_rejection_reasons: z.record(z.string(), z.number().int()).default({}),
  last_error: z.string().nullable().default(null),
});
export type AutoIngestStatus = z.infer<typeof AutoIngestStatusSchema>;

export const ManualIngestTriggerResponseSchema = z.object({
  status: z.string(),
  run_id: z.string().optional(),
  articles_inserted: z.number().int().default(0),
  rejected_short_or_invalid: z.number().int().default(0),
  duplicates_skipped: z.number().int().default(0),
  rejection_reasons: z.record(z.string(), z.number().int()).default({}),
  message: z.string(),
});
export type ManualIngestTriggerResponse = z.infer<
  typeof ManualIngestTriggerResponseSchema
>;

export const SystemHealthResponseSchema = z.object({
  status: z.string(),
  app_env: z.string(),
  postgres_connected: z.boolean(),
  active_sources: z.number().int(),
  total_articles: z.number().int(),
  total_clusters: z.number().int().default(0),
  articles_by_lang: z.record(z.string(), z.number()),
  qdrant: QdrantHealthInfoSchema,
  nlp: NLPServiceHealthSchema,
  last_ingestion: LastIngestionInfoSchema.nullable().default(null),
  auto_ingest: AutoIngestStatusSchema.nullable().default(null),
  process_rss_mb: z.number().default(0),
  llm_providers: z.array(z.string()).default([]),
  checkpointer_backend: z.enum(["postgres", "memory"]).default("memory"),
  langsmith_enabled: z.boolean().default(false),
  uptime_seconds: z.number().default(0),
});
export type SystemHealthResponse = z.infer<typeof SystemHealthResponseSchema>;

export const SearchScopeDaysSchema = z.union([
  z.literal(7),
  z.literal(14),
  z.literal(30),
]);
export type SearchScopeDays = z.infer<typeof SearchScopeDaysSchema>;

export interface ChatStreamRequestPayload {
  search_scope_days?: SearchScopeDays;
  question: string;
  thread_id?: string | null;
  retrieval_mode?: RetrievalMode;
  enable_corrective_loop?: boolean;
  cluster_id?: string | null;
}

export interface EvalCompareRequestPayload {
  question: string;
}
