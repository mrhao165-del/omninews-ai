import { afterEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";
import {
  ApiAbortError,
  extractApiErrorDetail,
  fetchJsonWithSchema,
  getApiBaseUrl,
} from "@/lib/api-client";
import { isSafeHttpUrl } from "@/lib/formatters";
import {
  ArticleFeedItemSchema,
  ArticleListResponseSchema,
  EvalCompareResponseSchema,
  EventClusterDetailResponseSchema,
  EventListResponseSchema,
  FeedViewModeSchema,
  PulseAnalyticsResponseSchema,
  SystemHealthResponseSchema,
  ThreadHistoryResponseSchema,
} from "@/lib/schemas";

describe("schemas-contract & formatters", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
  });

  it("validates SystemHealthResponse contract matching FastAPI main.py", () => {
    const payload = {
      status: "ok",
      app_env: "development",
      postgres_connected: true,
      active_sources: 12,
      total_articles: 96,
      total_clusters: 92,
      articles_by_lang: { vi: 48, en: 48 },
      qdrant: {
        exists: true,
        collection_name: "omninews_chunks",
        status: "green",
        vectors: ["dense"],
        sparse_vectors: ["sparse"],
        payload_indexes: ["lang", "topic"],
        payload_index_types: { lang: "keyword", topic: "keyword" },
        points_count: 315,
      },
      nlp: {
        ready: true,
        intra_op_threads: 4,
        worker_concurrency: 2,
        models: {
          bge_m3: {
            name: "BAAI/bge-m3",
            loaded: true,
            model_path: "/models/bge_m3.onnx",
            size_mb: 540.5,
            quantized_int8: true,
          },
        },
      },
      last_ingestion: null,
      process_rss_mb: 3261.44,
      llm_providers: ["gemini", "groq", "openrouter"],
      checkpointer_backend: "postgres",
      uptime_seconds: 120.5,
    };

    const parsed = SystemHealthResponseSchema.safeParse(payload);
    expect(parsed.success).toBe(true);
  });

  it("validates Pulse, EventList, EventDetail, ThreadHistory, and EvalCompare schemas", () => {
    expect(
      PulseAnalyticsResponseSchema.safeParse({
        window_hours: 24,
        window_days: 1,
        cutoff_utc: "2026-11-30T19:00:00Z",
        reference_utc: "2026-12-01T19:00:00Z",
        resolved_entity_keys: [],
        total_articles: 12,
        fastest_growing_topic: "tech_ai",
        vi_breakdown: {
          lang: "vi",
          total_articles: 6,
          positive_count: 3,
          neutral_count: 2,
          negative_count: 1,
          positive_pct: 50,
          neutral_pct: 33.33,
          negative_pct: 16.67,
        },
        en_breakdown: {
          lang: "en",
          total_articles: 6,
          positive_count: 4,
          neutral_count: 1,
          negative_count: 1,
          positive_pct: 66.67,
          neutral_pct: 16.67,
          negative_pct: 16.67,
        },
        sentiment_divergence_pct: 16.67,
        hourly_series: [],
        daily_series: [],
        top_entities: [],
        top_clusters: [],
        duration_ms: 14.2,
        summary_markdown_vi: "Ổn định",
      }).success
    ).toBe(true);

    expect(
      EventListResponseSchema.safeParse({
        items: [],
        total: 0,
        page: 1,
        page_size: 12,
        has_next: false,
      }).success
    ).toBe(true);

    expect(FeedViewModeSchema.safeParse("articles").success).toBe(true);
    expect(FeedViewModeSchema.safeParse("events").success).toBe(true);
    expect(FeedViewModeSchema.safeParse("invalid").success).toBe(false);

    expect(
      ArticleFeedItemSchema.safeParse({
        id: "22222222-2222-4222-8222-222222222221",
        title: "Bài báo đơn lẻ chưa gom cụm",
        lead_excerpt: "Đoạn tóm tắt ngắn gọn.",
        canonical_url: "https://vnexpress.net/sample.html",
        source_name: "VnExpress",
        lang: "vi",
        published_at: "2026-12-28T10:00:00Z",
        topic: "tech_ai",
        sentiment_label: "positive",
        cluster_id: null,
      }).success
    ).toBe(true);

    expect(
      ArticleListResponseSchema.safeParse({
        items: [],
        total: 0,
        page: 1,
        page_size: 20,
        has_next: false,
      }).success
    ).toBe(true);

    expect(
      EventClusterDetailResponseSchema.safeParse({
        cluster: {
          cluster_id: "00000000-0000-0000-0000-000000000001",
          canonical_title_vi: "NVIDIA công bố chip mới",
          summary_vi: null,
          primary_topic: "tech_ai",
          first_seen_at: "2026-12-01T08:00:00Z",
          last_updated_at: "2026-12-01T10:00:00Z",
          vi_article_count: 1,
          en_article_count: 1,
          total_articles: 2,
          lang_coverage: "bilingual",
          sentiment_pos_count: 2,
          sentiment_neu_count: 0,
          sentiment_neg_count: 0,
          sources: [],
          top_entities: [],
        },
        articles: [],
        comparison: {
          vi_breakdown: { lang: "vi" },
          en_breakdown: { lang: "en" },
          sentiment_divergence_pct: 0,
          earliest_lang: null,
          earliest_source: null,
          lag_minutes_between_en_and_vi: null,
          shared_entities: [],
        },
      }).success
    ).toBe(true);

    expect(
      ThreadHistoryResponseSchema.safeParse({
        thread_id: "t-1",
        messages: [{ role: "user", content: "Chào" }],
        last_sources: [],
        last_verification_passed: null,
      }).success
    ).toBe(true);

    expect(
      EvalCompareResponseSchema.safeParse({
        question: "AI?",
        naive: {
          pipeline: "naive",
          retrieval_mode: "naive_dense",
          enable_corrective_loop: false,
          answer_vi: "Kết quả A [1].",
          sources: [],
          total_latency_ms: 500,
        },
        agentic: {
          pipeline: "agentic",
          retrieval_mode: "full_hybrid_rerank",
          enable_corrective_loop: true,
          answer_vi: "Kết quả D [1].",
          sources: [],
          total_latency_ms: 800,
        },
        delta_summary: {
          en_sources_delta: 2,
          total_sources_delta: 3,
          citation_rate_delta: 0.1,
          latency_delta_ms: 300,
          agentic_used_corrective_loop: true,
        },
      }).success
    ).toBe(true);
  });

  it("blocks unsafe URI schemes cleanly", () => {
    expect(isSafeHttpUrl("https://vnexpress.net/tin-tuc")).toBe(true);
    expect(isSafeHttpUrl("http://example.com")).toBe(true);
    expect(isSafeHttpUrl("javascript:alert(1)")).toBe(false);
    expect(isSafeHttpUrl("data:text/html,<script>alert(1)</script>")).toBe(false);
    expect(isSafeHttpUrl("not a url")).toBe(false);
  });

  it("parses both string and FastAPI array validation details and separates ApiAbortError", async () => {
    expect(extractApiErrorDetail({ detail: "Quá tải" }, "Fallback")).toBe("Quá tải");
    expect(
      extractApiErrorDetail(
        {
          detail: [
            { loc: ["body", "cluster_id"], msg: "Invalid UUID" },
            { loc: ["query", "hours"], msg: "Must be >= 1" },
          ],
        },
        "Fallback"
      )
    ).toBe("cluster_id: Invalid UUID; hours: Must be >= 1");
    expect(extractApiErrorDetail({}, "Fallback")).toBe("Fallback");

    const abortCtrl = new AbortController();
    abortCtrl.abort();
    await expect(
      fetchJsonWithSchema("/api/v1/system/health", z.object({}), {
        signal: abortCtrl.signal,
      })
    ).rejects.toBeInstanceOf(ApiAbortError);
  });

  it("resolves split-horizon SSR vs Browser API base URLs properly", () => {
    vi.stubEnv("NEXT_PUBLIC_API_BASE_URL", "http://localhost:8000/");
    vi.stubEnv("API_INTERNAL_BASE_URL", "http://api:8000/");

    // In jsdom environment `window` is defined -> uses NEXT_PUBLIC_API_BASE_URL
    expect(getApiBaseUrl()).toBe("http://localhost:8000");

    // Simulate Node SSR (`typeof window === "undefined"`) without type suppressions
    const origWindow = globalThis.window;
    Reflect.deleteProperty(globalThis, "window");
    try {
      expect(getApiBaseUrl()).toBe("http://api:8000");
    } finally {
      Object.defineProperty(globalThis, "window", {
        value: origWindow,
        configurable: true,
        writable: true,
      });
    }
  });
});
