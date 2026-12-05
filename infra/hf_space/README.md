---
title: OmniNews AI API
emoji: 📡
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# OmniNews AI — Cross-Lingual News Intelligence API (Production Deploy)

Stateless FastAPI + LangGraph Multi-Agent + ONNX Runtime (`INT8`) backend running on Hugging Face Spaces (16 GB RAM Free Tier, port `7860`), paired with Supabase PostgreSQL, Qdrant Cloud, and a Next.js 15 frontend on Vercel.

> Production deployment excludes offline evaluation routes (`/api/v1/eval/*`) via `APP_ENV=production` and `API_ENABLE_EVAL_ENDPOINTS=false`.

## Space Dockerfile Setup
Copy `infra/Dockerfile.api`, `.dockerignore`, `infra/entrypoint.api.sh`, `apps/api/pyproject.toml`, `apps/api/uv.lock`, `apps/api/src/`, `apps/api/alembic/`, and `apps/api/alembic.ini` into the Space repository, placing `infra/Dockerfile.api` as root `Dockerfile` (keeping `apps/api/...` COPY paths intact).

## Required Hugging Face Space Variables (Public)
- `APP_ENV=production`
- `API_ENABLE_EVAL_ENDPOINTS=false`
- `OMP_NUM_THREADS=2`
- `MKL_NUM_THREADS=2`
- `NLP_INTRA_OP_THREADS=2`
- `NLP_WORKER_CONCURRENCY=1`
- `NLP_PRELOAD_ON_STARTUP=false`
- `AUTO_INGEST_ENABLED=true`
- `AUTO_INGEST_INTERVAL_MINUTES=30`
- `RUN_DB_MIGRATIONS_ON_STARTUP=false` (set `true` on initial deploy if tables are not yet migrated)
- `CORS_ALLOWED_ORIGINS=["https://<your-vercel-app>.vercel.app"]`
- `NLP_SENTIMENT_HF_REPO=<your-username>/omninews-xlmr-sentiment-int8`
- `NLP_GLINER_HF_REPO=<your-username>/omninews-gliner-multi-int8`
- `NLP_BGE_M3_HF_REPO=<your-username>/omninews-bge-m3-int8`
- `NLP_RERANKER_HF_REPO=<your-username>/omninews-bge-reranker-v2-m3-int8`

## Required Hugging Face Space Secrets (Private)
- `DATABASE_URL` (`postgresql+asyncpg://...` Supabase Pooler URL; `:6543` PgBouncer is automatically detected to disable asyncpg/psycopg prepared statement caches)
- `QDRANT_URL`
- `QDRANT_API_KEY`
- `INGEST_SECRET` (strong random secret shared ONLY with GitHub Actions `cron-ingest.yml`)
- `GEMINI_API_KEY`
- `GEMINI_API_KEY_2` (optional secondary quota isolation key)
- `GROQ_API_KEY`
- `OPENROUTER_API_KEY` (optional fallback)
- `TAVILY_API_KEY` (optional web fallback)
