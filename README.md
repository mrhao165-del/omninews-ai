# OmniNews AI — Cross-Lingual Real-Time News Intelligence & Corrective Multi-Agent RAG

[![CI](https://img.shields.io/badge/CI-3_Jobs_Verified-16a34a?style=flat-square)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12%20%7C%20FastAPI%20%7C%20LangGraph-2563eb?style=flat-square)](apps/api/pyproject.toml)
[![Frontend](https://img.shields.io/badge/Next.js_15-TypeScript_Strict%20%7C%20shadcn%2Fui-0f172a?style=flat-square)](apps/web/package.json)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-4x_QInt8_CPU-f59e0b?style=flat-square)](packages/nlp_training/MODEL_CARD.md)
[![RAGAS Gate 5](https://img.shields.io/badge/RAGAS_Composite-0.9473_(%2B33.37%25)-10b981?style=flat-square)](evals/reports/benchmark_results.md)
[![Graphify](https://img.shields.io/badge/Graphify-2689_Nodes_%7C_144.9x_Token_Reduction-6366f1?style=flat-square)](#4-phân-tích-kiến-trúc-từ-graphify-knowledge-graph)

**OmniNews AI** là hệ thống tổng hợp, đối chiếu tin tức **Việt Nam – Quốc tế (`VI + EN`)** theo thời gian thực và trợ lý **Corrective Multi-Agent RAG** có khả năng tự đánh giá, viết lại truy vấn và tìm kiếm bổ sung. Toàn bộ hệ thống NLP vận hành **không cần GPU** (thuần **CPU ONNX Runtime INT8**), kèm phòng thủ bảo mật nhiều lớp (`Defense-in-Depth`) và luôn tổng hợp câu trả lời chuẩn xác **100% bằng Tiếng Việt kèm trích dẫn gốc `[1]`, `[2]`** (trỏ thẳng về cả báo Việt lẫn báo quốc tế).

---

## Mục Lục

- [1. Đường Link Đã Deploy & Hạ Tầng Cloud Thực Tế](#1-đường-link-đã-deploy--hạ-tầng-cloud-thực-tế)
- [2. Giao Diện Sản Phẩm Thực Tế](#2-giao-diện-sản-phẩm-thực-tế)
- [3. Sơ Đồ Kiến Trúc Hệ Thống (Mermaid Diagrams)](#3-sơ-đồ-kiến-trúc-hệ-thống-mermaid-diagrams)
- [4. Phân Tích Kiến Trúc Từ Graphify Knowledge Graph](#4-phân-tích-kiến-trúc-từ-graphify-knowledge-graph)
- [5. Hướng Dẫn Cài Đặt & Vận Hành Từ A–Z](#5-hướng-dẫn-cài-đặt--vận-hành-từ-a–z)
- [6. Danh Mục API Endpoints, 12 Nguồn Tin & CLI](#6-danh-mục-api-endpoints-12-nguồn-tin--cli)
- [7. Kết Quả Kiểm Chứng Định Lượng & Bảo Mật](#7-kết-quả-kiểm-chứng-định-lượng--bảo-mật)
- [8. Cấu Trúc Monorepo](#8-cấu-trúc-monorepo)

---

## 1. Đường Link Đã Deploy & Hạ Tầng Cloud Thực Tế

Hệ thống hiện đang vận hành trực tuyến theo mô hình **Stateless Compute + Managed Storage**:

| Thành phần | Nền tảng / Region | Đường dẫn / Định danh | Ghi chú vận hành |
| :--- | :--- | :--- | :--- |
| **Frontend Web Product** | **Vercel Production** (`sin1` Singapore) | **[https://omninews-ai.vercel.app](https://omninews-ai.vercel.app)** | Next.js 15 App Router, ISR 30s, SSE Streaming client, Proxy `/api/ingest/trigger` bảo vệ bằng `INGEST_SECRET` server-side |
| **Backend AI API + ONNX** | **Modal Serverless** (`us-east`, `8 GB RAM / 2 vCPU`) | **[https://mr-hao165--omninews-ai-api-fastapi-app.us-east.modal.run](https://mr-hao165--omninews-ai-api-fastapi-app.us-east.modal.run)** | FastAPI + LangGraph + 4 model ONNX `QInt8` CPU + Auto-Ingest Scheduler (mỗi 30 phút, `MAX_NEW_ARTICLES=8`) |
| **API Health Telemetry** | Modal Endpoint | **[`/api/v1/system/health`](https://mr-hao165--omninews-ai-api-fastapi-app.us-east.modal.run/api/v1/system/health)** | Kiểm tra PostgreSQL, Qdrant payload indexes, 4 model ONNX & bộ nhớ RSS |
| **OpenAPI / Swagger UI** | Modal Endpoint | **[`/docs`](https://mr-hao165--omninews-ai-api-fastapi-app.us-east.modal.run/docs)** | Tự động ẩn nhóm route đánh giá `/api/v1/eval/*` khi `APP_ENV=production` |
| **PostgreSQL 17 + Checkpointer** | **Supabase** (Transaction Pooler `:6543`) | Managed PostgreSQL 17 | Lưu `sources`, `articles`, `event_clusters`, `entities`, `ingestion_runs`, và LangGraph `AsyncPostgresSaver` (`prepare_threshold=None`) |
| **Hybrid Vector Database** | **Qdrant Cloud** (`1 GB Free Tier`) | Collection `omninews_chunks_v1` | Dense (`1024d`) + Sparse RRF cùng 7 payload indexes (`article_id`, `cluster_id`, `entities_normalized`, `lang`, `published_at_ts`, `sentiment_label`, `topic`) |
| **ONNX INT8 Model Registry** | **Hugging Face Hub** (`4` repos công khai) | [`omninews-xlmr-sentiment-int8`](https://huggingface.co/Heikapu/omninews-xlmr-sentiment-int8) · [`omninews-gliner-multi-int8`](https://huggingface.co/Heikapu/omninews-gliner-multi-int8) · [`omninews-bge-m3-int8`](https://huggingface.co/Heikapu/omninews-bge-m3-int8) · [`omninews-bge-reranker-v2-m3-int8`](https://huggingface.co/Heikapu/omninews-bge-reranker-v2-m3-int8) | Tự động nạp lười (`NLP_PRELOAD_ON_STARTUP=false`) và cache vào Modal Volume `/app/.cache/huggingface` |

### Các Route Chính Trên Bản Deploy

- **[https://omninews-ai.vercel.app/](https://omninews-ai.vercel.app/)** — Bảng tin Đa ngữ (`Bilingual Pulse Feed`), KPI chênh lệch tin Việt–Anh 24h, biểu đồ nhịp độ tin, thực thể nổi bật và nút **"Quét tin mới ngay"**.
- **`https://omninews-ai.vercel.app/events/<clusterId>`** — Trang đối chiếu sự kiện xuyên ngôn ngữ (`VI vs EN` timeline, độ trễ lan truyền, chênh lệch cảm xúc, thực thể đồng xuất hiện).
- **[https://omninews-ai.vercel.app/research](https://omninews-ai.vercel.app/research)** — Trợ lý nghiên cứu AI (`SSE Streaming`, hiển thị luồng suy nghĩ LangGraph, trích dẫn popover `[1]`, `[2]`, lưu lịch sử hội thoại theo `thread_id`).
- **Tắt hệ thống đánh giá trên môi trường Public Deploy:** `/system` (Vercel) và `/api/v1/eval/*` (Modal) chủ động trả **`HTTP 404`** khi `APP_ENV=production` và `NEXT_PUBLIC_ENABLE_EVAL_SYSTEM=false` nhằm bảo vệ quota LLM.

---

## 2. Giao Diện Sản Phẩm Thực Tế

| Bảng tin Đa ngữ (`/` — Dark Editorial) | Bảng tin Đa ngữ (`/` — Light Mode) |
| :---: | :---: |
| ![Home Dark](docs/assets/screenshots/home_dark.png) | ![Home Light](docs/assets/screenshots/home_light.png) |

| Đối chiếu Sự kiện Song ngữ (`/events/[clusterId]`) | Trợ lý AI Workspace (`/research`) | Mobile `375px` (`0px` tràn ngang) |
| :---: | :---: | :---: |
| ![Event Detail](docs/assets/screenshots/event_detail_dark.png) | ![Research SSE](docs/assets/screenshots/research_sse_dark.png) | ![Mobile Feed](docs/assets/screenshots/home_mobile_dark.png) |

---

## 3. Sơ Đồ Kiến Trúc Hệ Thống (Mermaid Diagrams)

### 3.1. Topology Hạ Tầng Cloud & Dịch Vụ Ngoài

```mermaid
flowchart TB
    User["Người dùng Web Browser"] -->|"HTTPS / ISR 30s"| Vercel["Vercel Next.js 15 App (sin1)<br/>omninews-ai.vercel.app"]
    Vercel -->|"Client SSE Stream / REST"| Modal["Modal FastAPI + ONNX Runtime (us-east)<br/>8 GB RAM · 2 vCPU · Timeout 600s"]
    Vercel -->|"POST /api/ingest/trigger<br/>X-Ingest-Secret (Server-Side)"| Modal

    subgraph Stores["Managed Cloud Storage"]
        Supabase[("Supabase PostgreSQL 17<br/>Transaction Pooler :6543<br/>prepare_threshold=None")]
        Qdrant[("Qdrant Cloud Hybrid<br/>Collection: omninews_chunks_v1<br/>7 Payload Indexes")]
        HF["Hugging Face Hub + Modal Volume<br/>4x ONNX INT8 Bundles (~1.84 GiB)"]
    end

    subgraph External["LLM Fallback & Web Search"]
        LLM["LLMRouter Chain:<br/>Gemini -> Gemini Key2 -> Groq -> OpenRouter -> Ollama"]
        Web["Web Fallback (Anti-SSRF):<br/>Tavily -> DuckDuckGo + Trafilatura"]
    end

    Modal <-->|"SQLAlchemy asyncpg &<br/>LangGraph AsyncPostgresSaver"| Supabase
    Modal <-->|"Hybrid Dense + Sparse RRF<br/>& cluster_id Payload Sync"| Qdrant
    Modal -->|"Lazy Load + Cache"| HF
    Modal <-->|"Structured JSON & astream_text"| LLM
    Modal <-->|"Khi thiếu ngữ cảnh nội bộ"| Web
```

### 3.2. Pipeline Thu Thập 8 Tầng, Làm Giàu ONNX & Gom Cụm 72h

```mermaid
flowchart LR
    RSS["12 Nguồn Tin (6 VI + 6 EN)<br/>VnExpress, CafeF, Tuổi Trẻ, VnEconomy,<br/>Al Jazeera, CNBC, TechCrunch, Verge, HN, ArXiv"] --> L14

    subgraph Gate["Quality Gate 8 Tầng (pipeline.py · quality_gate.py · network_security.py)"]
        L14["Tầng 1–4: Anti-SSRF DNS Check · MIME/2MB Cap<br/>Canonical URL + SHA-256 · Lọc Video/Infographic"]
        L58["Tầng 5–8: Trafilatura Text (>=400 chars, >=65 từ, >=3 câu)<br/>Strict langdetect · SimHash (Hamming<=6) · 14d Freshness"]
        L14 --> L58
    end

    L58 -->|"Lưu bài viết cô lập SAVEPOINT"| NLP

    subgraph ONNX["Zero-PyTorch CPU ONNX Runtime INT8 (service.py · ~1.84 GiB)"]
        M1["xlm-roberta-base INT8<br/>(347.25 MB · Sentiment + Temp Scaling)"]
        M2["gliner_multi-v2.1 INT8<br/>(445.77 MB · Zero-Shot NER + Canonicalizer)"]
        M3["SemanticNewsChunker<br/>(350–450 tok) -> BGE-M3 INT8 (543.30 MB)"]
    end

    NLP["ArticleEnrichmentProcessor"] --> ONNX
    ONNX --> Cluster["EventClusteringService (72h Window)<br/>Cosine + Entity Overlap + Time Decay"]
    Cluster --> PG[("PostgreSQL 17<br/>articles, event_clusters, entities")]
    Cluster --> QD[("Qdrant Hybrid RRF<br/>Dense 1024d + Sparse + cluster_id")]
```

### 3.3. Sơ Đồ LangGraph Multi-Agent Corrective RAG (`OmniNewsGraph`)

Khớp chính xác 1:1 với các node và conditional edge trong [apps/api/src/agent/graph.py](apps/api/src/agent/graph.py#L30-L66):

```mermaid
flowchart TD
    START(["START"]) --> N1["IntentAndBilingualQuery<br/>Phân loại Intent & sinh cặp query_vi + query_en"]
    N1 -->|"route_after_intent == 'PoliteRefusal'"| PR["PoliteRefusal<br/>Từ chối lịch sự câu hỏi ngoài phạm vi"]
    N1 -->|"route_after_intent == 'HybridRetrieveAndRerank'"| N2["HybridRetrieveAndRerank<br/>Qdrant RRF (k=24) -> Stratified Pool (8)<br/>-> ONNX bge-reranker-v2-m3 INT8 (top 6)"]
    N2 --> N3["RelevanceGrader<br/>Chấm điểm ngữ cảnh + Thống kê SQL nếu cần"]
    N3 -->|"make_grader_router: need rewrite/web<br/>(Circuit Breaker loop_count < 2)"| N4["QueryRewriteAndWebFallback<br/>Viết lại truy vấn / Tavily + DuckDuckGo (Anti-SSRF)"]
    N4 --> N2
    N3 -->|"make_grader_router: đủ bằng chứng<br/>hoặc đạt giới hạn MAX_LOOPS=2"| N5["VietnameseSynthesizer<br/>Tổng hợp Tiếng Việt + Bọc &lt;untrusted_news_context&gt;"]
    N5 --> N6["CitationAndLanguageValidator<br/>Kiểm tra [1], [2], xóa link lậu, ép chuẩn Tiếng Việt"]
    N6 --> END(["END"])
    PR --> END
```

### 3.4. Luồng SSE Streaming, Bảo Mật & Lưu Checkpoint Supabase

```mermaid
sequenceDiagram
    autonumber
    actor User as Người dùng (/research)
    participant Web as Next.js 15 Client
    participant API as FastAPI SSE (Modal)
    participant RAG as HybridRetriever + ONNX Reranker
    participant LLM as LLMRouter (Gemini/Groq/OpenRouter)
    participant PG as Supabase PostgreSQL (:6543)

    User->>Web: Nhập câu hỏi + thread_id
    Web->>API: POST /api/v1/chat/stream (SSE)
    API->>PG: Đọc checkpoint hội thoại (prepare_threshold=None)
    API-->>Web: event: agent_step (IntentAndBilingualQuery)
    API->>RAG: Tìm kiếm lai Qdrant (VI+EN) & Rerank Top 6
    RAG-->>API: 6 chunks sạch (bọc trong &lt;untrusted_news_context&gt;)
    API-->>Web: event: agent_step (HybridRetrieveAndRerank / RelevanceGrader)
    API->>LLM: astream_text (khóa System Prompt chống Indirect Injection)
    loop Token Streaming
        LLM-->>API: Chunk văn bản tiếng Việt
        API-->>Web: event: token_delta
    end
    API->>API: CitationAndLanguageValidator (< 5ms)
    API->>PG: Lưu checkpoint aput_writes (AsyncPostgresSaver)
    API-->>Web: event: verification_report + event: done
    Web->>User: Hiển thị bài tổng hợp + CitationHoverCard [1], [2]
```

### 3.5. Bản Đồ Tri Thức Monorepo Từ Graphify (`2,689` Nodes · `135` Communities)

```mermaid
flowchart LR
    subgraph Graphify["Graphify Structural + Semantic Audit (220 files · 7,349 edges · 144.9x Token Reduction)"]
        S["God Node #1: Settings<br/>114 edges (config.py)"]
        NLP["God Node #3: NLPInferenceService<br/>59 edges (nlp/service.py)"]
        RT["God Node #7: OmniNewsAgentRuntime<br/>46 edges (agent/graph.py)"]
        DB["Core Models: Source (55) & Article (53)<br/>(db/models.py + Alembic)"]
        RET["Retrieval Hub: QueryPlan (47) & RetrievedSource (46)<br/>(agent/state.py + retrieval/)"]
    end

    S --> DB
    S --> NLP
    S --> RT
    DB --> Ingestion["Ingestion & 8-Layer Gate<br/>(pipeline.py · quality_gate.py)"]
    NLP --> ONNX["ONNX INT8 Suite & Training<br/>(packages/nlp_training)"]
    NLP --> RET
    RT --> API["FastAPI REST + SSE + Auth<br/>(apps/api/src/api/v1/)"]
    API --> Frontend["Next.js 15 Product UI<br/>(apps/web/src/)"]
    RT --> Evals["RAGAS & Stress Evals<br/>(evals/run_ragas.py · stress_test.py)"]
```

---

## 4. Phân Tích Kiến Trúc Từ Graphify Knowledge Graph

Hệ thống đã được lập đồ thị tri thức toàn phần bằng kỹ năng **Graphify** trên cả mã nguồn (`AST` deterministic) lẫn tài liệu đặc tả & ảnh chụp giao diện (`semantic extraction`):

- **Phạm vi quét:** **`220` files** (`200` file code Python/TS/YAML/Docker, `14` tài liệu Markdown specs/reports, `6` hình ảnh UI/SVG), **~`168,696` từ** (`179,266` corpus tokens), `0` file nhạy cảm bị bỏ qua, **`0` import cycles**.
- **Quy mô đồ thị:** **`2,689` nodes · `7,349` edges · `135` communities** (`92% EXTRACTED` · `8% INFERRED` với độ tin cậy trung bình `0.91` · `0% AMBIGUOUS`).
- **Hiệu quả nén ngữ cảnh (`graphify benchmark`):** Giảm từ **`179,266` tokens** xuống trung bình **`1,237` tokens/truy vấn** (**`144.9x` reduction ratio**; riêng câu hỏi *"what are the core abstractions"* đạt **`1,572.5x`** chỉ với `114` tokens).

### Top 10 God Nodes (Các Điểm Neo Trung Tâm Của Kiến Trúc)

| Hạng | Node / Symbol | Số kết nối | Vị trí mã nguồn | Vai trò kiến trúc |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `Settings` | **114** | [apps/api/src/core/config.py](apps/api/src/core/config.py) | Cầu nối trung tâm (`betweenness 0.044`), hợp nhất cấu hình DB/Supavisor, Qdrant, LLM fallback, Rate limit & Feature flags |
| 2 | `get_settings()` | **69** | [apps/api/src/core/config.py](apps/api/src/core/config.py) | Provider cấu hình cached cho FastAPI dependencies, Ingestion CLI và Scheduler |
| 3 | `NLPInferenceService` | **59** | [apps/api/src/nlp/service.py](apps/api/src/nlp/service.py) | Cầu nối ONNX CPU (`betweenness 0.027`) quản lý lazy-load + ThreadPoolExecutor cho 4 model `QInt8` |
| 4 | `Source` | **55** | [apps/api/src/db/models.py](apps/api/src/db/models.py) | Bảng đăng ký 12 nguồn báo VI/EN, chu kỳ poll và metadata tin cậy |
| 5 | `Article` | **53** | [apps/api/src/db/models.py](apps/api/src/db/models.py) | Thực thể bài báo đã qua Quality Gate 8 tầng, gắn `cluster_id` và vector sự kiện |
| 6 | `QueryPlan` | **47** | [apps/api/src/agent/state.py](apps/api/src/agent/state.py) | Hợp đồng kế hoạch truy vấn song ngữ (`query_vi` + `query_en` + `intent` + `filters`) |
| 7 | `OmniNewsAgentRuntime` | **46** | [apps/api/src/agent/graph.py](apps/api/src/agent/graph.py) | Runtime điều phối LangGraph `StateGraph`, checkpointer PostgreSQL, SSE stream và RAGAS eval adapter |
| 8 | `run_phase2_master_audit()` | **46** | [apps/api/src/nlp/master_audit.py](apps/api/src/nlp/master_audit.py) | Bộ kiểm định 8 trụ cột cho chất lượng ONNX INT8, Macro-F1, ECE & Clustering F1 |
| 9 | `RetrievedSource` | **46** | [apps/api/src/agent/state.py](apps/api/src/agent/state.py) | Mô hình nguồn truy xuất thống nhất cho Hybrid Qdrant RRF, Web Fallback & `CitationHoverCard` |
| 10 | `get_nlp_service()` | **45** | [apps/api/src/nlp/service.py](apps/api/src/nlp/service.py) | Singleton accessor dùng chung giữa Ingestion Enrichment, Event Clustering và Retrieval Reranker |

### Tái Tạo Đồ Thị Tri Thức Cục Bộ Với Graphify

*(Thư mục `graphify-out/` được loại trừ khỏi Git qua `.gitignore` để giữ repository tinh gọn cho CV; bạn có thể tái tạo đồ thị tương tác `graph.html` và truy vấn cục bộ bất kỳ lúc nào:)*

```powershell
uv tool install --upgrade graphifyy
graphify .
graphify query "How do ingestion, ONNX NLP, and LangGraph connect?"
graphify explain "OmniNewsAgentRuntime"
graphify path "AsyncIngestionPipeline" "OmniNewsAgentRuntime" --undirected
```

---

## 5. Hướng Dẫn Cài Đặt & Vận Hành Từ A–Z

### 5.1. Yêu Cầu Tiên Quyết

- **Python `3.12+`** (`< 3.13`, khuyến nghị quản lý bằng [`uv`](https://docs.astral.sh/uv/) `>= 0.6`)
- **Node.js `22.x`** và **`pnpm` `v10`** (`corepack enable && corepack prepare pnpm@10 --activate`)
- **Docker Desktop / Docker Engine `>= v24`** (với Docker Compose v2)
- Ít nhất 1 LLM API Key miễn phí (`GEMINI_API_KEY`, `GROQ_API_KEY`, hoặc chạy **`Ollama`** local).

### 5.2. Cấu Hình Biến Môi Trường (`.env`)

Sao chép file mẫu [`.env.example`](.env.example) ở thư mục gốc monorepo:

```powershell
Copy-Item .env.example .env
```

Các biến quan trọng cần kiểm tra trong `.env`:

| Biến môi trường | Mặc định Local Dev | Giá trị Production Deploy | Ý nghĩa |
| :--- | :--- | :--- | :--- |
| `APP_ENV` | `development` | `production` | Khi `production`, tự động tắt `/api/v1/eval/*` và kích hoạt fail-closed bảo mật |
| `DATABASE_URL` | `postgresql+asyncpg://omninews:omninews_dev@127.0.0.1:5432/omninews` | Supabase `:6543` URI | Tự động tắt `statement_cache_size` & `prepare_threshold` khi phát hiện `:6543` / `pooler.supabase.com` |
| `QDRANT_URL` / `QDRANT_API_KEY` | `http://127.0.0.1:6333` / rỗng | Qdrant Cloud URL + Key | Vector Store cho collection `omninews_chunks_v1` |
| `GEMINI_API_KEY` / `GEMINI_API_KEY_2` / `GROQ_API_KEY` | Trống (điền key của bạn) | Điền ít nhất 1–2 provider | Chuỗi Fallback: `Gemini -> Gemini Key2 -> Groq -> OpenRouter -> Ollama` |
| `TAVILY_API_KEY` | Tùy chọn | Tùy chọn | Web Fallback ưu tiên Tavily, tự rơi về DuckDuckGo nếu bỏ trống |
| `INGEST_SECRET` | Trống (dev) | Chuỗi random 32+ bytes | Bắt buộc khớp header `X-Ingest-Secret` (và server-side trên Vercel cho `/api/ingest/trigger`) |
| `NEWS_RETENTION_DAYS` | `7` | `7` | Bảng tin và truy vấn mặc định 7 ngày. Kho tuyển chọn có thể giữ bài đến 14 hoặc 30 ngày |
| `NEWS_RETENTION_BATCH_SIZE` | `100` | `100` | Kích thước tối đa mỗi lô xóa giao dịch PostgreSQL -> Outbox -> Qdrant |
| `NEWS_RETENTION_DELETE_ENABLED` | `false` | `false` *(chỉ bật sau kiểm định và phê duyệt riêng)* | Cờ an toàn mặc định tắt xóa dữ liệu vật lý cho tới khi hoàn tất kiểm tra vận hành |
| `NEXT_PUBLIC_API_BASE_URL` | `http://127.0.0.1:8000` (dev) / `:7860` (Docker) | URL Modal Backend | URL trình duyệt gọi SSE & REST API |
| `NEXT_PUBLIC_ENABLE_EVAL_SYSTEM` | `true` | `false` | `false` để gỡ tab `/system` khỏi bản deploy |
| `ENABLE_WEB_MANUAL_INGEST` | `true` | `true` (kèm `INGEST_SECRET`) | Bật/tắt nút **"Quét tin mới ngay"** trên giao diện Web |

> **Lưu ý trọng số ONNX INT8:** Khi khởi chạy mới mà chưa có thư mục `packages/nlp_training/artifacts/{onnx_int8,gliner_int8,bge_m3_int8,reranker_int8}`, hãy trỏ các biến môi trường `NLP_SENTIMENT_HF_REPO`, `NLP_GLINER_HF_REPO`, `NLP_BGE_M3_HF_REPO`, `NLP_RERANKER_HF_REPO` về bộ repo đã xuất sẵn (`Heikapu/omninews-*-int8`) để backend tự tải và cache trong lần dùng đầu tiên.

---

### 5.3. Cách 1 — Khởi Chạy Toàn Stack Với 1 Lệnh Docker Compose

Sử dụng [infra/docker-compose.yml](infra/docker-compose.yml) (chạy 4 container: `omninews-postgres`, `omninews-qdrant`, `omninews-api`, `omninews-web` — dùng `Dockerfile.api` Zero-PyTorch):

```powershell
# 1. Đã tạo .env và điền ít nhất GEMINI_API_KEY hoặc GROQ_API_KEY
# 2. Build & khởi chạy cả 4 container
docker compose -f infra/docker-compose.yml up -d --build

# 3. Kiểm tra trạng thái healthy của các service
docker compose -f infra/docker-compose.yml ps
```

Sau khi cả 4 container ở trạng thái `healthy`:
- **Ứng dụng Web:** `http://127.0.0.1:3000`
- **Backend API & Docs:** `http://127.0.0.1:7860/docs` *(bind `127.0.0.1` nhằm tránh lỗi treo loopback IPv6 `[::1]` trên Docker Desktop Windows)*

---

### 5.4. Cách 2 — Cài Đặt Chạy Dev Cục Bộ (Local Monorepo Setup)

Phù hợp khi lập trình Backend (`8000`), Frontend (`3000`), chạy bộ test/eval hoặc debug Agent:

#### Bước 1: Bật PostgreSQL 16 & Qdrant bằng Docker Dev

```powershell
docker compose -f infra/docker-compose.dev.yml up -d
```

#### Bước 2: Cài Backend (`apps/api`), Migrate DB & Bootstrap Nguồn Tin

```powershell
cd apps/api

# Cài dependencies + dev tools (mypy, ruff, pytest, ragas)
uv sync --frozen --dev

# Chạy Alembic migration tạo schema PostgreSQL
uv run alembic upgrade head

# Seed 12 nguồn tin mặc định (6 VI + 6 EN) & khởi tạo Qdrant Hybrid collection
uv run python -m src.ingestion.cli bootstrap

# (Tùy chọn) Chạy thử 1 lượt thu thập -> làm giàu ONNX -> gom cụm 72h
uv run python -m src.ingestion.cli ingest --max-per-source 5 --force
uv run python -m src.ingestion.cli enrich --only-unenriched
uv run python -m src.ingestion.cli cluster

# Chạy Backend FastAPI ở cổng 8000 (khớp NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000)
uv run uvicorn src.main:app --host 127.0.0.1 --port 8000 --reload
```

#### Bước 3: Cài Frontend (`apps/web`) & Chạy Dev Server

Mở terminal mới:

```powershell
cd apps/web
pnpm install --frozen-lockfile
pnpm dev
```

Truy cập `http://127.0.0.1:3000` (hoặc `/system` để xem Evaluation Cockpit khi `NEXT_PUBLIC_ENABLE_EVAL_SYSTEM=true`).

---

### 5.5. Cách 3 — Huấn Luyện / Xuất 4 Bộ Trọng Số ONNX INT8 (`packages/nlp_training`)

```powershell
cd packages/nlp_training
uv sync --frozen --dev

# Xây dữ liệu anti-leakage, fine-tune XLM-R Sentiment & xuất + kiểm định GATE 2
uv run python -m src.cli run-p21

# Đẩy trọn bộ 4 model INT8 (sentiment, gliner, bge-m3, reranker) lên Hugging Face Hub
$env:HF_TOKEN="<YOUR_HF_WRITE_TOKEN>"
uv run --project ../../apps/api python -m src.cli publish-bundle --namespace <your-hf-username>
```

---

### 5.6. Cách 4 — Triển Khai Cloud Thực Tế (`Modal + Vercel + Supabase + Qdrant Cloud`)

1. **Supabase & Qdrant Cloud:** Tạo Supabase Project (lấy Pooler DSN `:6543`), chạy `uv run alembic upgrade head`, tạo cluster Qdrant Cloud Free Tier và gọi `ensure_qdrant_collection(...)` để tạo đủ 7 payload indexes (`article_id`, `cluster_id`, `entities_normalized`, `lang`, `published_at_ts`, `sentiment_label`, `topic`).
2. **Backend trên Modal ([`infra/modal_app.py`](infra/modal_app.py)):**
   - Tạo Modal Secret `omninews-secrets` chứa biến production (`APP_ENV=production`, `API_ENABLE_EVAL_ENDPOINTS=false`, `DATABASE_URL`, `QDRANT_URL`, `QDRANT_API_KEY`, `INGEST_SECRET`, 4 biến `NLP_*_HF_REPO=Heikapu/omninews-*-int8`, LLM keys, `AUTO_INGEST_MAX_PER_SOURCE=4`, `AUTO_INGEST_MAX_NEW_ARTICLES=8`, `AUTO_INGEST_TIMEOUT_SEC=360`, `CORS_ALLOWED_ORIGINS`).
   - Deploy: `modal deploy infra/modal_app.py` (hoặc Docker SDK trên Hugging Face Spaces theo [infra/hf_space/README.md](infra/hf_space/README.md) + cron [`.github/workflows/cron-ingest.yml`](.github/workflows/cron-ingest.yml)).
3. **Frontend trên Vercel (`apps/web`, cấu hình [`apps/web/vercel.json`](apps/web/vercel.json)):**
   - Thiết lập `--build-env` & `--env`: `NEXT_PUBLIC_API_BASE_URL=<MODAL_URL>`, `NEXT_PUBLIC_ENABLE_EVAL_SYSTEM=false`.
   - Thiết lập chỉ runtime `--env` (không lộ phía client): `ENABLE_WEB_MANUAL_INGEST=true`, `INGEST_SECRET=<SAME_SECRET>`.
   - Deploy từ `apps/web`: `npx --yes vercel@latest deploy --prod --yes`.

---

## 6. Danh Mục API Endpoints, 12 Nguồn Tin & CLI

### 6.1. FastAPI v1 & Next.js Endpoints

| Method | Đường dẫn | Xác thực / Rate Limit | Chức năng |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/system/health` | Public (TTL cache 10s) | Telemetry PostgreSQL, Qdrant hybrid indexes, 4 model ONNX & Auto-Ingest |
| `GET` | `/api/v1/articles` | Public (TTL cache 10s + ISR 15s) | Danh sách bài báo lẻ mặc định 7 ngày (`168h`, `20` bài/trang), lọc `lang`, `topic`, `sentiment`, `entity` (`EXISTS`), `q`, kể cả bài chưa gom cụm |
| `GET` | `/api/v1/events` | Public (TTL cache 10s + ISR 15s) | Danh sách `EventCluster` trong cửa sổ 7 ngày, lọc `topic`, `lang_coverage`, `sentiment`, `entity`, `q` |
| `GET` | `/api/v1/events/{cluster_id}` | Public (TTL cache 10s + ISR 15s) | Chi tiết cụm sự kiện song ngữ (chỉ bài trong 7 ngày), timeline VI vs EN, độ lệch thời gian & sắc thái |
| `GET` | `/api/v1/analytics/pulse` | Public (TTL cache 10s + ISR 15s) | Chỉ số Nhịp đập đa ngữ 6h/24h/7d, chuỗi theo giờ, chủ đề tăng trưởng nhanh & top entities |
| `POST` | `/api/v1/chat/stream` | `15/minute` | SSE Stream LangGraph Corrective RAG (`agent_step`, `token_delta`, `verification_report`, `done`) |
| `GET` | `/api/v1/chat/threads/{thread_id}` | Public | Đọc lịch sử hội thoại nhiều lượt từ LangGraph checkpointer |
| `POST` | `/api/v1/admin/ingest` | Header `X-Ingest-Secret` | Kích hoạt thu thập & làm giàu có giới hạn (`max_per_source`, `max_new_articles`, lock chống chồng lấn `409`) |
| `POST` | `/api/ingest/trigger` *(Next.js)* | Same-origin + server `INGEST_SECRET` | Proxy nút **"Quét tin mới ngay"** (`maxDuration = 60`, `max_new_articles = 4`, gọi `revalidatePath`) |
| `POST` | `/api/v1/eval/compare` | `10/minute` *(Ẩn khi `production`)* | So sánh trực tiếp Naive Dense RAG vs Full Agentic RAG |
| `GET` | `/api/v1/eval/benchmark` | Public *(Ẩn khi `production`)* | Đọc kết quả RAGAS Ablation & GATE 5 (`evals/reports/benchmark_results.json`) |

### 6.2. 12 Nguồn Tin Mặc Định (`6 VI + 6 EN`)

Định nghĩa tại [apps/api/src/db/seed_sources.py](apps/api/src/db/seed_sources.py):
- **Tiếng Việt (`vi`):** `vnexpress_kinhdoanh` (VnExpress Kinh Doanh), `vnexpress_sohoa` (VnExpress Số Hóa), `vnexpress_thegioi` (VnExpress Thế Giới), `cafef_thitruong` (CafeF Thị Trường), `tuoitre_congnghe` (Tuổi Trẻ Nhịp Sống Số), `vneconomy_taichinh` (VnEconomy Tài Chính).
- **Quốc tế (`en`):** `aljazeera_world` (Al Jazeera World & Economy), `cnbc_finance_tech` (CNBC Top Finance & Tech), `techcrunch_ai` (TechCrunch), `theverge_ai` (The Verge AI), `hackernews_top` (Hacker News Firebase API), `arxiv_cs_ai` (ArXiv `cs.AI` & `cs.CL` Atom API).

### Kho tri thức 7/14/30 ngày (thử nghiệm, mặc định tắt)

Bảng tin giữ cửa sổ 7 ngày. Khi bật `NEWS_ARCHIVE_SEARCH_ENABLED`, Research đọc `GET /api/v1/chat/scopes` và gửi `search_scope_days` (7, 14 hoặc 30) trong chat. Hệ thống kiểm tra cả metadata vector và quyết định trong PostgreSQL. Nguồn web vẫn giới hạn 7 ngày.

Chấm điểm ngoại tuyến từ đa dạng nguồn, VI–EN, tính mới, quy mô, thực thể và nội dung. Ngưỡng 60/80 ứng với 14/30 ngày từ ngày đăng. Mỗi cụm tối đa 5 đại diện. Đây là chính sách thử nghiệm. Bài đơn nguồn dễ bị đánh giá thấp. Cần kiểm định bằng 200 nhãn thủ công theo `evals/datasets/retention_labels.template.csv` trước khi sử dụng để xóa.

Trên môi trường kiểm thử, nâng Alembic lên `0005_intelligent_retention`, bảo đảm đủ 9 index Qdrant (thêm `retain_until_ts` và `retention_tier`). Bật `NEWS_IMPORTANCE_SCORING_ENABLED`, chạy `uv run python -m src.ingestion.cli score-articles --backfill` để ghi quyết định và đồng bộ vector. Kiểm tra `backfill_ready` và số `deferred`. Mỗi thay đổi chính sách cần phiên bản mới và backfill mới. Khi thiếu quyết định, sai phiên bản hoặc đồng bộ chưa hoàn tất, bài được bảo vệ.

Giữ `NEWS_RETENTION_DELETE_ENABLED=false` kể cả trong 72 giờ chạy quan sát. Xóa cần cả scoring, `NEWS_INTELLIGENT_RETENTION_ENABLED`, checkpoint đúng phiên bản và phê duyệt riêng. `NEWS_RETENTION_TRIAL_MODE=true` giới hạn lần thử ở một giao dịch tối đa 20 bài mỗi phiên bản. Không tự chuyển sang xóa toàn bộ. Không quay lại worker cũ với cờ xóa bật.

### 6.3. Lệnh CLI Vận Hành & Kiểm Định

```powershell
# Trong apps/api, dùng DB kiểm thử đã nâng lên migration 0005
uv run python -m src.ingestion.cli score-articles --dry-run
uv run python -m src.ingestion.cli retention-report
uv run python -m src.ingestion.cli explain-retention --article-id <UUID>
uv run python -m src.ingestion.cli bootstrap|ingest|enrich|cluster|audit-quality
uv run python -m src.ingestion.cli retention --dry-run
# Không chạy --apply khi chưa hoàn tất đánh giá, sao lưu và phê duyệt.
uv run python -m src.ingestion.cli retention-audit
uv run python -m src.ingestion.cli verify-gate1|verify-p22|verify-gate2|audit-phase2|verify-p31|verify-p32|verify-gate3

# Chạy RAGAS Ablation Study & Docker Stress Gate (chạy từ thư mục gốc monorepo)
uv run --project apps/api python -m evals.run_ragas --limit 20
uv run --project apps/api python -m evals.stress_test --base-url http://127.0.0.1:7860 --measure-cold-start
```

---

## 7. Kết Quả Kiểm Chứng Định Lượng & Bảo Mật

### 7.1. RAGAS Ablation Study (`100` câu hỏi song ngữ $\times$ `4` cấu hình = `400` lượt)

Đánh giá độc lập bằng `gemini-embedding-001` trên [`evals/datasets/golden_bilingual_qa.jsonl`](evals/datasets/golden_bilingual_qa.jsonl):

| Cấu hình Pipeline | HitRate@6 | MRR@10 | Faithfulness | Answer Rel. | Context Prec. | Refusal (OOS) | VI Rate | Citation Rate | **Composite** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Config A:** Baseline Naive Dense (VI only) | 0.8250 | 0.7750 | 0.6540 | 0.8538 | 0.7262 | 0.0750 | 100.0% | 95.0% | **0.7103** |
| **Config B:** + Bilingual Query & Hybrid RRF | 0.9250 | 0.8848 | 0.7310 | 0.8135 | 0.8283 | 0.8500 | 100.0% | 98.0% | **0.8469** |
| **Config C:** + ONNX Reranker (`bge-reranker-v2-m3`) | 0.9125 | 0.9125 | 0.8474 | 0.8409 | 0.8678 | **0.9500** | 100.0% | **100.0%** | **0.8945** |
| **Config D: Full OmniNews LangGraph Corrective RAG** | **0.9875** | **0.9875** | **0.9450** | **0.8783** | **0.9357** | 0.9000 | **100.0%** | **100.0%** | **0.9473** |

- **Ablation Gain (`Config D` vs `Config A`):** **`+33.37%`** (`0.7103 -> 0.9473`, đạt **`6/6` tiêu chí GATE 5**).

### 7.2. Bộ 4 Mô Hình ONNX Runtime `QInt8` Thuần CPU

Chi tiết tại [`packages/nlp_training/MODEL_CARD.md`](packages/nlp_training/MODEL_CARD.md) — tổng dung lượng **`1,880.68 MB` (~`1.84 GiB`)**:

| Thành phần | Backbone & Chiến lược lượng tử hóa | Kích thước | Độ chính xác & Tốc độ CPU |
| :--- | :--- | :---: | :--- |
| **`onnx_int8` (Sentiment)** | Fine-tuned `xlm-roberta-base`, Two-Stage `QInt8` + Temperature `T*=1.2100` | `347.25 MB` (`-67.27%`) | `VI Macro-F1 = 0.8542`, `EN Macro-F1 = 0.9093` (drop `<=0.18%`), `ECE = 0.0397`, `p95 = 34.52ms` |
| **`gliner_int8` (Zero-Shot NER)** | `gliner_multi-v2.1` Outlier-Aware `QInt8` (giữ FP32 cho `BiLSTM` & `span_rep_layer`) + Alias Canonicalizer | `445.77 MB` | `CPU p95 = 82.42ms`, `100%` trùng khớp thực thể EN–VI chuẩn hóa |
| **`bge_m3_int8` (Hybrid Embed)** | `BAAI/bge-m3` graph-fused `sparse_linear` head + Per-Channel `QInt8` | `543.30 MB` (`-74.88%`) | `CPU p95 = 79.01ms`, gom cụm 72h đạt `Pairwise F1 = 0.9434` (`Precision = 1.0000`) |
| **`reranker_int8` (Cross-Encoder)** | `BAAI/bge-reranker-v2-m3` Two-Stage Per-Channel Dynamic `QInt8` | `544.36 MB` | Logit `r = 0.99951` vs FP32, nâng `MRR@10 +21.15%`, trễ Hybrid+Rerank `p95 = 653.19ms` |

### 7.3. Kiểm Định Chất Lượng, Bảo Mật & Stress Gate

| Hạng mục | Kết quả thực chứng |
| :--- | :--- |
| **Security Red-Teaming** | **`48/48` PASSED**, vô hiệu hóa **`22/22` (`100%`)** Indirect Prompt Injection (`<untrusted_news_context>` + Unicode Hygiene + Deterministic Citation/Markdown Guard), chặn SSRF/DNS-Rebinding, SQLi & XSS |
| **Docker Stress Gate** | Multi-stage Zero-PyTorch (`omninews-api: 1.63 GB`, `omninews-web: 328 MB`): Cold Start **`6.9s`** (`<= 25s`), tải đồng thời 10 luồng **`0` lỗi 5xx**, Peak API RAM **`3.887 GiB`** (`<= 6.0 GiB`) |
| **CI/CD Pipelines** | 3 job tự động trên [`.github/workflows/ci.yml`](.github/workflows/ci.yml): Backend (`ruff`, `mypy --strict`, AST async/security audit, pytest `>=75%` cov), Frontend (`typecheck`, `lint`, `vitest 19/19`, `next build`, Playwright E2E `3/3`), Evals Integrity & Secret Hygiene (`0` secret leak) |

### 7.4. Lệnh Chạy Bộ Kiểm Thử Local

```powershell
# Backend lint, typecheck & unit/security tests (từ apps/api)
cd apps/api
uv run ruff check . ; uv run ruff format --check . ; uv run mypy src tests
$env:APP_ENV="test"; uv run pytest -q -m "not onnx and not live_llm"

# Frontend typecheck, lint, Vitest & production build (từ apps/web)
cd ../web
pnpm typecheck ; pnpm lint ; pnpm test ; pnpm build
```

---

## 8. Cấu Trúc Monorepo

```text
omninews-ai/
├── README.md                        # Tài liệu tổng quan kiến trúc, sơ đồ & hướng dẫn cài đặt
├── .env.example                     # Mẫu biến môi trường cho Local Dev & Production
├── .gitignore                       # Bảo vệ secrets, caches, weights & tài liệu nội bộ
├── .github/workflows/
│   ├── ci.yml                       # CI 3 jobs: Backend, Frontend+E2E, Evals/Secrets Hygiene
│   └── cron-ingest.yml              # Zero-sleep GitHub Actions Cron (mỗi 2h)
├── apps/
│   ├── api/                         # FastAPI + LangGraph + Ingestion 8 tầng + ONNX Runtime INT8 + Alembic
│   └── web/                         # Next.js 15 App Router + TypeScript 5 Strict + Tailwind v4 + shadcn/ui
├── packages/
│   └── nlp_training/                # Fine-tune XLM-R + Export 4x ONNX INT8 + MODEL_CARD.md
├── evals/                           # Golden Dataset song ngữ (100 mẫu), RAGAS ablation & stress test
├── infra/                           # Dockerfile.api/web, docker-compose(.dev).yml, modal_app.py
└── docs/assets/screenshots/         # Ảnh giao diện UI phục vụ hiển thị trong README.md
```
