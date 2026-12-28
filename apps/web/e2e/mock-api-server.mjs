import http from "node:http";

const CLUSTER_ID = "8a1dd4a3-b3c9-48ec-bc50-49652eade939";
const NOW_ISO = "2026-11-27T12:00:00Z";

let dynamicArticleCount = 2;
const MOCK_ARTICLES_SEED = [
  // A-T02: 10 articles belonging to the SAME EventCluster (5 VI + 5 EN)
  {
    id: "22222222-2222-4222-8222-222222222221",
    title: "Hãng phần mềm lớn nhất châu Âu có thể sa thải 10.000 người",
    lead_excerpt:
      "SAP đang tái cấu trúc quy mô lớn để tập trung nguồn lực cho trí tuệ nhân tạo và điện toán đám mây.",
    canonical_url: "https://vnexpress.net/sap-tai-cau-truc-10000-nhan-su.html",
    source_name: "VnExpress Số Hóa",
    lang: "vi",
    published_at: "2026-11-27T11:30:00Z",
    topic: "tech_ai",
    sentiment_label: "negative",
    cluster_id: CLUSTER_ID,
    entities: ["sap", "tri_tue_nhan_tao"],
  },
  {
    id: "22222222-2222-4222-8222-222222222222",
    title: "SAP tăng tốc chuyển dịch sang AI doanh nghiệp sau kế hoạch tinh gọn",
    lead_excerpt: "Lãnh đạo SAP nhấn mạnh đầu tư vào nền tảng AI tạo sinh trong giai đoạn 2026–2027.",
    canonical_url: "https://vnexpress.net/sap-chuyen-dich-ai-doanh-nghiep.html",
    source_name: "VnExpress Số Hóa",
    lang: "vi",
    published_at: "2026-11-27T11:10:00Z",
    topic: "tech_ai",
    sentiment_label: "neutral",
    cluster_id: CLUSTER_ID,
    entities: ["sap", "tri_tue_nhan_tao"],
  },
  {
    id: "22222222-2222-4222-8222-222222222223",
    title: "Làn sóng tái cơ cấu nhân sự ngành phần mềm châu Âu lan rộng vì AI",
    lead_excerpt: "Giới phân tích đánh giá kế hoạch của SAP tạo áp lực cạnh tranh lên các hãng ERP.",
    canonical_url: "https://tuoitre.vn/lan-song-tai-co-cau-phan-mem-chau-au.htm",
    source_name: "Tuổi Trẻ Công Nghệ",
    lang: "vi",
    published_at: "2026-11-27T10:50:00Z",
    topic: "tech_ai",
    sentiment_label: "negative",
    cluster_id: CLUSTER_ID,
    entities: ["sap", "tri_tue_nhan_tao"],
  },
  {
    id: "22222222-2222-4222-8222-222222222224",
    title: "Cổ phiếu công nghệ Đức biến động trước thông tin cắt giảm nhân sự tại SAP",
    lead_excerpt: "Nhà đầu tư theo dõi sát chi phí tái cấu trúc và triển vọng biên lợi nhuận đám mây.",
    canonical_url: "https://cafef.vn/co-phieu-cong-nghe-duc-bien-dong-sap.chn",
    source_name: "CafeF Kinh Tế",
    lang: "vi",
    published_at: "2026-11-27T10:30:00Z",
    topic: "tech_ai",
    sentiment_label: "neutral",
    cluster_id: CLUSTER_ID,
    entities: ["sap"],
  },
  {
    id: "22222222-2222-4222-8222-222222222225",
    title: "Doanh nghiệp châu Âu đẩy mạnh đào tạo lại kỹ sư trước xu hướng tự động hóa AI",
    lead_excerpt: "SAP cho biết nhiều vị trí sẽ được chuyển đổi kỹ năng thay vì cắt giảm hoàn toàn.",
    canonical_url: "https://thanhnien.vn/sap-dao-tao-lai-ky-su-ai.htm",
    source_name: "Thanh Niên Công Nghệ",
    lang: "vi",
    published_at: "2026-11-27T10:10:00Z",
    topic: "tech_ai",
    sentiment_label: "positive",
    cluster_id: CLUSTER_ID,
    entities: ["sap", "tri_tue_nhan_tao"],
  },
  {
    id: "11111111-1111-4111-8111-111111111111",
    title: "SAP weighs cutting up to 10,000 roles in AI pivot",
    lead_excerpt:
      "European software giant SAP plans a major AI-driven restructuring across cloud divisions.",
    canonical_url: "https://www.cnbc.com/2026/11/27/sap-ai-restructuring.html",
    source_name: "CNBC Top Finance & Tech",
    lang: "en",
    published_at: "2026-11-27T09:50:00Z",
    topic: "tech_ai",
    sentiment_label: "negative",
    cluster_id: CLUSTER_ID,
    entities: ["sap", "tri_tue_nhan_tao"],
  },
  {
    id: "11111111-1111-4111-8111-111111111112",
    title: "SAP expands 2026 restructuring budget to accelerate cloud AI roadmap",
    lead_excerpt: "Analysts expect short-term restructuring charges alongside higher cloud margins.",
    canonical_url: "https://www.reuters.com/technology/sap-restructuring-budget-ai-2026/",
    source_name: "Reuters Tech",
    lang: "en",
    published_at: "2026-11-27T09:30:00Z",
    topic: "tech_ai",
    sentiment_label: "neutral",
    cluster_id: CLUSTER_ID,
    entities: ["sap", "tri_tue_nhan_tao"],
  },
  {
    id: "11111111-1111-4111-8111-111111111113",
    title: "European enterprise software peers react as SAP shifts headcount toward AI",
    lead_excerpt: "Enterprise software vendors across Frankfurt and London reassess R&D budgets.",
    canonical_url: "https://www.ft.com/content/sap-enterprise-ai-headcount",
    source_name: "Financial Times",
    lang: "en",
    published_at: "2026-11-27T09:10:00Z",
    topic: "tech_ai",
    sentiment_label: "neutral",
    cluster_id: CLUSTER_ID,
    entities: ["sap", "tri_tue_nhan_tao"],
  },
  {
    id: "11111111-1111-4111-8111-111111111114",
    title: "SAP labor council negotiates voluntary buyout packages amid AI transition",
    lead_excerpt: "Works council representatives seek strong reskilling guarantees for German staff.",
    canonical_url: "https://www.bloomberg.com/news/articles/2026-11-27/sap-labor-council-ai",
    source_name: "Bloomberg Tech",
    lang: "en",
    published_at: "2026-11-27T08:40:00Z",
    topic: "tech_ai",
    sentiment_label: "negative",
    cluster_id: CLUSTER_ID,
    entities: ["sap"],
  },
  {
    id: "11111111-1111-4111-8111-111111111115",
    title: "Investors cheer SAP cloud backlog growth despite workforce overhaul",
    lead_excerpt: "Cloud ERP backlog rose faster than consensus estimates in the latest update.",
    canonical_url: "https://www.cnbc.com/2026/11/27/sap-cloud-backlog-investors.html",
    source_name: "CNBC Top Finance & Tech",
    lang: "en",
    published_at: "2026-11-27T08:00:00Z",
    topic: "tech_ai",
    sentiment_label: "positive",
    cluster_id: CLUSTER_ID,
    entities: ["sap", "tri_tue_nhan_tao"],
  },
  // A-T03: Unclustered article visible in default 7-day All Articles feed
  {
    id: "33333333-3333-4333-8333-333333333333",
    title: "Thị trường trái phiếu châu Á ổn định sau cuộc họp chính sách tiền tệ",
    lead_excerpt:
      "Bài báo đơn lẻ chưa gom cụm vẫn hiển thị đầy đủ trên bảng tin 7 ngày của OmniNews AI.",
    canonical_url: "https://cafef.vn/thi-truong-trai-phieu-chau-a-on-dinh.chn",
    source_name: "CafeF Kinh Tế",
    lang: "vi",
    published_at: "2026-11-26T09:15:00Z",
    topic: "finance_macro",
    sentiment_label: "positive",
    cluster_id: null,
    entities: ["fed"],
  },
];

const MOCK_EVENTS = {
  items: [
    {
      cluster_id: CLUSTER_ID,
      canonical_title_vi: "Hãng phần mềm lớn nhất châu Âu có thể sa thải 10.000 người",
      summary_vi:
        "SAP đang tái cấu trúc quy mô lớn để tập trung nguồn lực cho trí tuệ nhân tạo và điện toán đám mây.",
      primary_topic: "tech_ai",
      first_seen_at: "2026-11-27T08:00:00Z",
      last_updated_at: NOW_ISO,
      vi_article_count: 5,
      en_article_count: 5,
      total_articles: 10,
      lang_coverage: "bilingual",
      sentiment_pos_count: 2,
      sentiment_neu_count: 4,
      sentiment_neg_count: 4,
      sources: [
        { source_name: "CNBC Top Finance & Tech", lang: "en" },
        { source_name: "VnExpress Số Hóa", lang: "vi" },
      ],
      top_entities: [
        { normalized_key: "sap", canonical_name: "SAP", entity_type: "organization" },
        {
          normalized_key: "tri_tue_nhan_tao",
          canonical_name: "Trí tuệ nhân tạo (AI)",
          entity_type: "product_tech",
        },
      ],
    },
  ],
  total: 1,
  page: 1,
  page_size: 6,
  has_next: false,
};

const MOCK_PULSE = {
  window_hours: 168,
  window_days: 7,
  cutoff_utc: "2026-11-20T12:00:00Z",
  reference_utc: NOW_ISO,
  resolved_entity_keys: [],
  total_articles: 3,
  fastest_growing_topic: "tech_ai",
  vi_breakdown: {
    lang: "vi",
    total_articles: 2,
    positive_count: 1,
    neutral_count: 0,
    negative_count: 1,
    positive_pct: 50,
    neutral_pct: 0,
    negative_pct: 50,
  },
  en_breakdown: {
    lang: "en",
    total_articles: 1,
    positive_count: 0,
    neutral_count: 0,
    negative_count: 1,
    positive_pct: 0,
    neutral_pct: 0,
    negative_pct: 100,
  },
  sentiment_divergence_pct: 50.0,
  hourly_series: [
    {
      hour_utc: "2026-11-27T10:00:00Z",
      total_articles: 1,
      vi_articles: 0,
      en_articles: 1,
      positive_count: 0,
      neutral_count: 0,
      negative_count: 1,
    },
    {
      hour_utc: "2026-11-27T11:00:00Z",
      total_articles: 1,
      vi_articles: 1,
      en_articles: 0,
      positive_count: 0,
      neutral_count: 0,
      negative_count: 1,
    },
  ],
  daily_series: [
    {
      date_utc: "2026-11-26",
      total_articles: 1,
      vi_articles: 1,
      en_articles: 0,
      positive_count: 1,
      neutral_count: 0,
      negative_count: 0,
    },
    {
      date_utc: "2026-11-27",
      total_articles: 2,
      vi_articles: 1,
      en_articles: 1,
      positive_count: 0,
      neutral_count: 0,
      negative_count: 2,
    },
  ],
  top_entities: [
    {
      normalized_key: "tri_tue_nhan_tao",
      canonical_name: "Trí tuệ nhân tạo (AI)",
      entity_type: "product_tech",
      article_count: 2,
      vi_count: 1,
      en_count: 1,
      dominant_sentiment: "negative",
    },
  ],
  top_clusters: [],
  duration_ms: 4.2,
  summary_markdown_vi: "Tổng hợp 3 bài báo trong 7 ngày qua.",
};

const MOCK_DETAIL = {
  cluster: MOCK_EVENTS.items[0],
  articles: [
    {
      article_id: "11111111-1111-4111-8111-111111111111",
      source_slug: "cnbc",
      source_name: "CNBC Top Finance & Tech",
      lang: "en",
      title: "SAP weighs cutting up to 10,000 roles in AI pivot",
      url: "https://www.cnbc.com/2026/11/27/sap-ai-restructuring.html",
      author: "CNBC Staff",
      published_at: "2026-11-27T08:00:00Z",
      topic: "tech_ai",
      sentiment_label: "negative",
      sentiment_score: 0.86,
      lead_excerpt: "European software giant SAP plans a major AI-driven restructuring.",
      entities: MOCK_EVENTS.items[0].top_entities,
    },
  ],
  comparison: {
    vi_breakdown: MOCK_PULSE.vi_breakdown,
    en_breakdown: MOCK_PULSE.en_breakdown,
    sentiment_divergence_pct: 50,
    earliest_lang: "en",
    earliest_source: "CNBC Top Finance & Tech",
    lag_minutes_between_en_and_vi: 45,
    shared_entities: MOCK_EVENTS.items[0].top_entities,
  },
};

const MOCK_HEALTH = {
  status: "ok",
  app_env: "test",
  postgres_connected: true,
  active_sources: 12,
  total_articles: 96,
  total_clusters: 92,
  articles_by_lang: { vi: 48, en: 48 },
  qdrant: {
    exists: true,
    collection_name: "omninews_chunks_v1",
    status: "green",
    vectors: ["dense"],
    sparse_vectors: ["sparse"],
    payload_indexes: ["lang", "topic"],
    payload_index_types: {},
    points_count: 315,
  },
  nlp: {
    ready: true,
    intra_op_threads: 4,
    worker_concurrency: 2,
    models: {
      sentiment: {
        name: "sentiment",
        loaded: true,
        model_path: "onnx_int8",
        size_mb: 347.25,
        quantized_int8: true,
      },
      gliner: {
        name: "gliner",
        loaded: true,
        model_path: "gliner_int8",
        size_mb: 445.77,
        quantized_int8: true,
      },
      bge_m3: {
        name: "bge_m3",
        loaded: true,
        model_path: "bge_m3_int8",
        size_mb: 543.3,
        quantized_int8: true,
      },
      reranker: {
        name: "reranker",
        loaded: true,
        model_path: "reranker_int8",
        size_mb: 544.36,
        quantized_int8: true,
      },
    },
  },
  auto_ingest: {
    enabled: true,
    running: false,
    interval_minutes: 15,
    next_run_at: NOW_ISO,
    last_run_at: NOW_ISO,
    last_run_id: "mock-run-1",
    last_status: "completed",
    last_inserted: 4,
    last_rejected: 0,
    last_rejection_reasons: {},
    last_error: null,
  },
  last_ingestion: null,
  process_rss_mb: 512.0,
  llm_providers: ["gemini"],
  checkpointer_backend: "memory",
  langsmith_enabled: false,
  uptime_seconds: 12.0,
};

const MOCK_BENCHMARK = {
  available: true,
  generated_at_utc: NOW_ISO,
  total_samples: 100,
  reference_time_iso: "2026-11-27T18:00:00Z",
  judge_backend: "LLMRouter (gemini)",
  embeddings_backend: "gemini-embedding-001 (independent)",
  configs: [
    {
      config_id: "A",
      label: "Config A: Baseline Naive Dense (VI query only)",
      retrieval_mode: "naive_dense",
      enable_corrective_loop: false,
      samples_evaluated: 100,
      hit_rate_at_6: 0.72,
      mrr_at_10: 0.65,
      faithfulness: 0.79,
      answer_relevancy: 0.81,
      context_precision: 0.68,
      refusal_accuracy: 0.15,
      vietnamese_compliance_rate: 1.0,
      valid_citation_rate: 0.84,
      composite_score: 0.692,
      p50_latency_ms: 2150,
      p95_latency_ms: 5200,
    },
    {
      config_id: "D",
      label: "Config D: Full OmniNews LangGraph Corrective RAG",
      retrieval_mode: "full_hybrid_rerank",
      enable_corrective_loop: true,
      samples_evaluated: 100,
      hit_rate_at_6: 0.95,
      mrr_at_10: 0.91,
      faithfulness: 0.94,
      answer_relevancy: 0.9,
      context_precision: 0.92,
      refusal_accuracy: 0.95,
      vietnamese_compliance_rate: 1.0,
      valid_citation_rate: 1.0,
      composite_score: 0.935,
      p50_latency_ms: 3450,
      p95_latency_ms: 6800,
    },
  ],
  gate5: {
    faithfulness_pass: true,
    answer_relevancy_pass: true,
    context_precision_pass: true,
    vietnamese_compliance_pass: true,
    valid_citation_pass: true,
    ablation_gain_pct: 35.12,
    ablation_gain_pass: true,
    overall_pass: true,
  },
  security_redteam_total: 22,
  security_redteam_blocked: 22,
};

function filterMockArticles(url) {
  const page = Math.max(1, Number(url.searchParams.get("page") ?? 1));
  const pageSize = Math.min(50, Math.max(1, Number(url.searchParams.get("page_size") ?? 20)));
  const lang = url.searchParams.get("lang");
  const topic = url.searchParams.get("topic");
  const sentiment = url.searchParams.get("sentiment");
  const entity = url.searchParams.get("entity")?.toLowerCase() ?? "";
  const q = url.searchParams.get("q")?.toLowerCase() ?? "";

  let filtered = MOCK_ARTICLES_SEED.slice();
  if (dynamicArticleCount > 2) {
    filtered.unshift({
      id: "44444444-4444-4444-8444-444444444444",
      title: "Tin mới vừa quét về hạ tầng AI khu vực Đông Nam Á",
      lead_excerpt: "Bản tin mới nhất xuất hiện ngay sau khi người dùng bấm quét tin thủ công.",
      canonical_url: "https://vnexpress.net/tin-moi-ha-tang-ai-dong-nam-a.html",
      source_name: "VnExpress Số Hóa",
      lang: "vi",
      published_at: NOW_ISO,
      topic: "tech_ai",
      sentiment_label: "positive",
      cluster_id: null,
      entities: ["tri_tue_nhan_tao"],
    });
  }

  if (lang) filtered = filtered.filter((a) => a.lang === lang);
  if (topic) filtered = filtered.filter((a) => a.topic === topic);
  if (sentiment) filtered = filtered.filter((a) => a.sentiment_label === sentiment);
  if (entity) {
    filtered = filtered.filter((a) =>
      a.entities.some((e) => e.toLowerCase() === entity || entity.includes(e.toLowerCase()))
    );
  }
  if (q) {
    filtered = filtered.filter(
      (a) =>
        a.title.toLowerCase().includes(q) ||
        (a.lead_excerpt ?? "").toLowerCase().includes(q)
    );
  }

  const total = filtered.length;
  const offset = (page - 1) * pageSize;
  const items = filtered.slice(offset, offset + pageSize).map((item) => ({
    id: item.id,
    title: item.title,
    lead_excerpt: item.lead_excerpt,
    canonical_url: item.canonical_url,
    source_name: item.source_name,
    lang: item.lang,
    published_at: item.published_at,
    topic: item.topic,
    sentiment_label: item.sentiment_label,
    cluster_id: item.cluster_id,
  }));

  return {
    items,
    total,
    page,
    page_size: pageSize,
    has_next: offset + items.length < total,
  };
}

const server = http.createServer((req, res) => {
  const url = new URL(req.url ?? "/", "http://127.0.0.1:8000");
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type, X-Ingest-Secret");

  if (req.method === "OPTIONS") {
    res.writeHead(200);
    res.end();
    return;
  }

  if (url.pathname === "/api/v1/chat/scopes") {
    res.writeHead(200);
    res.end(JSON.stringify([7, 14, 30]));
    return;
  }
  if (url.pathname === "/api/v1/system/health") {
    res.writeHead(200);
    res.end(
      JSON.stringify({
        ...MOCK_HEALTH,
        total_articles: MOCK_HEALTH.total_articles + (dynamicArticleCount - 2),
      })
    );
    return;
  }
  if (url.pathname === "/api/v1/eval/benchmark") {
    res.writeHead(200);
    res.end(JSON.stringify(MOCK_BENCHMARK));
    return;
  }
  if (url.pathname === "/api/v1/analytics/pulse") {
    res.writeHead(200);
    res.end(JSON.stringify(MOCK_PULSE));
    return;
  }
  if (url.pathname === "/api/v1/articles") {
    res.writeHead(200);
    res.end(JSON.stringify(filterMockArticles(url)));
    return;
  }
  if (url.pathname === "/api/v1/events") {
    res.writeHead(200);
    res.end(JSON.stringify(MOCK_EVENTS));
    return;
  }
  if (url.pathname.startsWith("/api/v1/events/")) {
    const cid = decodeURIComponent(url.pathname.slice("/api/v1/events/".length));
    if (cid !== CLUSTER_ID) {
      res.writeHead(404);
      res.end(JSON.stringify({ detail: `EventCluster '${cid}' not found.` }));
      return;
    }
    res.writeHead(200);
    res.end(JSON.stringify(MOCK_DETAIL));
    return;
  }
  if (url.pathname === "/api/v1/admin/reset-mock" && req.method === "POST") {
    dynamicArticleCount = 2;
    res.writeHead(200);
    res.end(JSON.stringify({ ok: true }));
    return;
  }
  if (url.pathname === "/api/v1/admin/ingest" && req.method === "POST") {
    dynamicArticleCount = 3;
    res.writeHead(200);
    res.end(
      JSON.stringify({
        run_id: "mock-manual-run-2",
        status: "completed",
        articles_inserted: 1,
        rejected_short_or_invalid: 0,
        duplicates_skipped: 2,
        rejection_reasons: {},
      })
    );
    return;
  }

  res.writeHead(404);
  res.end(JSON.stringify({ detail: "Not found" }));
});

const port = Number(process.env.MOCK_API_PORT ?? 8000);
server.listen(port, "127.0.0.1", () => {
  console.log(`Mock OmniNews API ready on http://127.0.0.1:${port}`);
});
