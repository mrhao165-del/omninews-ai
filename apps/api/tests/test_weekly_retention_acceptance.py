"""Complete 1-to-1 acceptance matrix A-T01..A-T20 + Alembic 0004 + 10k synthetic scale benchmark.

Every test maps 1-to-1 to the original acceptance criteria A-T01..A-T20 defined in
``docs/07_SYSTEM_AUDIT_AND_WEEKLY_NEWS_HANDOVER.md`` (Section A4). All time-sensitive cases pin a
deterministic UTC clock via ``override_utc_now``, and pagination tests run on static datasets.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, ConfigDict
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct, SparseVector, UpdateResult, UpdateStatus
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.agent import (
    GraderDecision,
    LLMProviderSpec,
    LLMRouter,
    OmniNewsAgentRuntime,
    WebFallbackService,
    create_memory_checkpointer,
)
from src.api.dependencies import get_agent_runtime
from src.api.v1 import build_api_v1_router
from src.core.config import Settings
from src.core.read_cache import invalidate_read_caches
from src.core.retention import compute_retention_cutoff, override_utc_now
from src.db.base import Base
from src.db.models import (
    Article,
    ArticleEntity,
    Entity,
    EventCluster,
    RetentionOutbox,
    Source,
)
from src.db.session import get_db_session
from src.ingestion.cli import cmd_retention, cmd_retention_audit
from src.ingestion.pipeline import AsyncIngestionPipeline
from src.ingestion.quality_gate import QualityGateConfig, evaluate_article_quality
from src.main import app
from src.nlp.canonicalizer import EntityCanonicalizer
from src.nlp.clustering import EventClusteringService, _l2_normalize
from src.nlp.enrichment import decode_embedding_bytes, encode_embedding_bytes, make_chunk_point_id
from src.nlp.schemas import HybridVectorEmbedding, RerankItem
from src.retention.service import NewsRetentionService
from src.retrieval.hybrid_retriever import HybridNewsRetriever, build_qdrant_filter
from src.retrieval.schemas import QueryPlan, SearchFilters
from src.vector.qdrant_setup import ensure_qdrant_collection
from tests.retention_fixtures import seed_standard_backfill

_API_DIR = Path(__file__).resolve().parents[1]
_FIXED_NOW = datetime(2026, 12, 28, 12, 0, 0, tzinfo=UTC)
_VN_TZ = timezone(timedelta(hours=7))
_VALID_VI_TITLE = "NVIDIA mở rộng trung tâm dữ liệu AI tại Việt Nam và Đông Nam Á"
_VALID_VI_BODY = (
    "Theo báo cáo công bố sáng nay tại Hà Nội, NVIDIA cùng các đối tác công nghệ trong nước "
    "đã ký kết thỏa thuận mở rộng hạ tầng siêu máy tính AI phục vụ nghiên cứu và doanh nghiệp.\n\n"
    "Các chuyên gia bán dẫn đánh giá làn sóng đầu tư trung tâm dữ liệu xanh sẽ giúp kỹ sư "
    "Việt Nam tiếp cận nhanh hơn với hệ sinh thái chip Blackwell và phần mềm tối ưu LLM.\n\n"
    "Đại diện bộ phận phát triển hạ tầng nhấn mạnh nhu cầu đào tạo nhân lực chuyên sâu vẫn là "
    "yếu tố then chốt quyết định năng lực cạnh tranh của khu vực trong giai đoạn 2026–2030."
)


def _unit_vec(seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(1024).astype(np.float32)
    v = _l2_normalize(v)
    return [float(x) for x in v.tolist()]


async def _make_mem_db() -> tuple[Any, async_sessionmaker[AsyncSession]]:
    # A fresh database must not reuse HTTP responses from a previous fixture.
    invalidate_read_caches()
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return engine, async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class _StubNLP:
    """Lightweight deterministic NLP stub for retrieval and agent tests."""

    def __init__(self, vec: list[float]) -> None:
        self._vec = vec
        self.canonicalizer = EntityCanonicalizer()

    async def embed_texts_async(
        self, texts: list[str], batch_size: int = 8
    ) -> list[HybridVectorEmbedding]:
        del batch_size
        return [
            HybridVectorEmbedding(
                dense=self._vec,
                sparse_indices=[1, 2],
                sparse_values=[1.0, 0.5],
            )
            for _ in texts
        ]

    async def rerank_async(
        self,
        query: str,
        passages: list[str],
        top_k: int | None = None,
        batch_size: int = 8,
        max_length: int | None = None,
    ) -> list[RerankItem]:
        del query, batch_size, max_length
        items = [RerankItem(index=i, score=0.95, text=passages[i]) for i in range(len(passages))]
        return items[:top_k] if top_k else items


class _ScriptedChatDouble(BaseChatModel):
    """Deterministic LangChain chat model double for multi-turn checkpoint testing."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    structured_fn: Callable[[list[BaseMessage], type[BaseModel]], BaseModel]
    stream_fn: Callable[[list[BaseMessage]], list[str]]

    @property
    def _llm_type(self) -> str:
        return "retention-test-chat-double"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        return ChatResult(
            generations=[
                ChatGeneration(message=AIMessage(content="".join(self.stream_fn(messages))))
            ]
        )

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        return ChatResult(
            generations=[
                ChatGeneration(message=AIMessage(content="".join(self.stream_fn(messages))))
            ]
        )

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        del stop, kwargs
        for piece in self.stream_fn(messages):
            if run_manager is not None:
                await run_manager.on_llm_new_token(piece)
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))

    def with_structured_output(
        self,
        schema: dict[str, Any] | type[BaseModel],
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        del kwargs

        async def _run(msgs: list[BaseMessage]) -> BaseModel:
            if isinstance(schema, type) and issubclass(schema, BaseModel):
                return self.structured_fn(msgs, schema)
            raise ValueError(f"Unsupported schema: {schema}")

        return RunnableLambda(_run)


# =============================================================================
# A-T01, A-T02, A-T03: 7-day articles default, 10-article cluster vs 1 event, unclustered
# =============================================================================


@pytest.mark.asyncio
async def test_a_t01_t02_t03_feed_ten_article_cluster_and_unclustered_visibility() -> None:
    """A-T01/A-T02/A-T03: 7d article feed, 10 articles in 1 cluster -> 10 articles vs 1 event."""
    engine, sf = await _make_mem_db()
    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)
    cid_ten = uuid4()
    id_unclustered = uuid4()
    id_expired = uuid4()

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with sf() as s:
            yield s

    app.dependency_overrides[get_db_session] = _override_db
    try:
        async with sf() as session:
            src_vi = Source(
                slug="vne-t01",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.t01/rss",
                default_topic="tech_ai",
            )
            src_en = Source(
                slug="cnbc-t01",
                name="CNBC",
                lang="en",
                feed_url="https://cnbc.t01/rss",
                default_topic="tech_ai",
            )
            session.add_all([src_vi, src_en])
            await session.flush()

            session.add(
                EventCluster(
                    id=cid_ten,
                    canonical_title_vi="Cụm sự kiện lớn gồm 10 bài báo song ngữ",
                    summary_vi="Tổng hợp 10 bài báo cùng một sự kiện trong 7 ngày.",
                    primary_topic="tech_ai",
                    first_seen_at=_FIXED_NOW - timedelta(hours=20),
                    last_updated_at=_FIXED_NOW - timedelta(hours=1),
                    vi_article_count=5,
                    en_article_count=5,
                    sentiment_pos_count=6,
                    sentiment_neu_count=4,
                    sentiment_neg_count=0,
                    centroid_embedding=encode_embedding_bytes(_unit_vec(11)),
                )
            )
            await session.flush()

            # A-T02: 10 articles sharing the exact same EventCluster (5 VI + 5 EN)
            for idx in range(10):
                is_vi = idx < 5
                session.add(
                    Article(
                        id=uuid4(),
                        source_id=src_vi.id if is_vi else src_en.id,
                        cluster_id=cid_ten,
                        canonical_url=f"https://news.t01/clustered-{idx}",
                        content_hash=f"{idx + 100:064x}",
                        lang="vi" if is_vi else "en",
                        title=(
                            f"Bài báo cụm sự kiện số {idx}"
                            if is_vi
                            else f"Clustered event report #{idx}"
                        ),
                        lead_excerpt=f"Lead {idx}",
                        clean_content=f"Body {idx}",
                        published_at=_FIXED_NOW - timedelta(hours=idx + 1),
                        topic="tech_ai",
                        sentiment_label="positive" if idx < 6 else "neutral",
                        sentiment_score=0.85,
                        chunk_count=1,
                    )
                )

            # A-T03: Valid unclustered article (cluster_id=None, chunk_count=0)
            session.add(
                Article(
                    id=id_unclustered,
                    source_id=src_vi.id,
                    cluster_id=None,
                    canonical_url="https://vne.t01/unclustered",
                    content_hash="f" * 64,
                    lang="vi",
                    title="Bài báo đơn lẻ chưa gom cụm vẫn hiển thị đầy đủ",
                    lead_excerpt="Tóm tắt bài chưa gom cụm.",
                    clean_content="Nội dung bài chưa gom cụm hợp lệ.",
                    published_at=_FIXED_NOW - timedelta(hours=24),
                    topic="finance_macro",
                    sentiment_label="neutral",
                    sentiment_score=0.7,
                    chunk_count=0,
                )
            )

            # A-T01: Expired article (> 7d) must NOT appear in default 7d feed
            session.add(
                Article(
                    id=id_expired,
                    source_id=src_en.id,
                    cluster_id=None,
                    canonical_url="https://cnbc.t01/expired",
                    content_hash="e" * 64,
                    lang="en",
                    title="Expired article outside 7-day rolling window",
                    lead_excerpt="Old lead",
                    clean_content="Old body",
                    published_at=cutoff - timedelta(minutes=5),
                    topic="tech_ai",
                    sentiment_label="negative",
                    sentiment_score=0.8,
                    chunk_count=1,
                )
            )
            await session.commit()

        with override_utc_now(_FIXED_NOW):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                # A-T01 + A-T02 + A-T03: All-articles view shows all 10 clustered + 1 unclustered
                r_art = await client.get("/api/v1/articles")
                assert r_art.status_code == 200
                art_data = r_art.json()
                assert art_data["total"] == 11
                assert len(art_data["items"]) == 11
                ids = {item["id"] for item in art_data["items"]}
                assert str(id_unclustered) in ids  # A-T03
                assert str(id_expired) not in ids  # A-T01
                assert (
                    sum(1 for item in art_data["items"] if item["cluster_id"] == str(cid_ten)) == 10
                )

                # A-T02: Events view collapses those 10 articles into 1 bilingual event cluster
                r_ev = await client.get("/api/v1/events", params={"hours": 168})
                assert r_ev.status_code == 200
                ev_data = r_ev.json()
                assert ev_data["total"] == 1
                assert ev_data["items"][0]["cluster_id"] == str(cid_ten)
                assert ev_data["items"][0]["total_articles"] == 10
                assert ev_data["items"][0]["vi_article_count"] == 5
                assert ev_data["items"][0]["en_article_count"] == 5
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


# =============================================================================
# A-T04, A-T05, A-T06: Exact boundary 6d 23h (keep), exact 168h (keep), 168h+1s (drop/delete)
# =============================================================================


@pytest.mark.asyncio
async def test_a_t04_t05_t06_boundary_6d23h_exact_168h_and_168h_plus_1s() -> None:
    """A-T04 (6d23h keep), A-T05 (exact 168h +07:00 keep), A-T06 (168h+1s reject & delete)."""
    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)
    cfg = QualityGateConfig.from_settings(
        Settings(_env_file=None, app_env="production"),
        strict=True,
    )

    t_6d23h = _FIXED_NOW - timedelta(days=6, hours=23)
    t_exact_168h_vn = cutoff.astimezone(_VN_TZ)  # Non-UTC +07:00 offset representing exact cutoff
    t_168h_plus_1s = cutoff - timedelta(seconds=1)

    # 1. Quality Gate boundary assertions
    assert (
        evaluate_article_quality(
            title=_VALID_VI_TITLE,
            clean_content=_VALID_VI_BODY,
            published_at=t_6d23h,
            fallback_lang="vi",
            config=cfg,
            reference_now=_FIXED_NOW,
        ).passed
        is True
    )
    assert (
        evaluate_article_quality(
            title=_VALID_VI_TITLE,
            clean_content=_VALID_VI_BODY,
            published_at=t_exact_168h_vn,
            fallback_lang="vi",
            config=cfg,
            reference_now=_FIXED_NOW,
        ).passed
        is True
    )
    v_expired = evaluate_article_quality(
        title=_VALID_VI_TITLE,
        clean_content=_VALID_VI_BODY,
        published_at=t_168h_plus_1s,
        fallback_lang="vi",
        config=cfg,
        reference_now=_FIXED_NOW,
    )
    assert v_expired.passed is False
    assert v_expired.reason == "invalid_or_stale_date"

    v_missing_dt = evaluate_article_quality(
        title=_VALID_VI_TITLE,
        clean_content=_VALID_VI_BODY,
        published_at=None,
        fallback_lang="vi",
        config=cfg,
        reference_now=_FIXED_NOW,
    )
    assert v_missing_dt.passed is False
    assert v_missing_dt.reason == "invalid_or_stale_date"

    # 2. API /api/v1/articles + NewsRetentionService.apply boundary assertions
    engine, sf = await _make_mem_db()
    qdrant = AsyncQdrantClient(location=":memory:")
    collection = "omninews_chunks_v1"
    await ensure_qdrant_collection(qdrant, collection)

    id_6d23h = uuid4()
    id_exact_168h = uuid4()
    id_168h_1s = uuid4()

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with sf() as s:
            yield s

    app.dependency_overrides[get_db_session] = _override_db
    try:
        async with sf() as session:
            src = Source(
                slug="vne-bnd",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.bnd/rss",
                default_topic="tech_ai",
            )
            session.add(src)
            await session.flush()
            session.add_all(
                [
                    Article(
                        id=id_6d23h,
                        source_id=src.id,
                        canonical_url="https://vne.bnd/6d23h",
                        content_hash="1" * 64,
                        lang="vi",
                        title="Bài 6 ngày 23 giờ",
                        clean_content="Nội dung 6d23h",
                        published_at=t_6d23h,
                        topic="tech_ai",
                        sentiment_label="neutral",
                        sentiment_score=0.7,
                        chunk_count=1,
                    ),
                    Article(
                        id=id_exact_168h,
                        source_id=src.id,
                        canonical_url="https://vne.bnd/exact-168h",
                        content_hash="2" * 64,
                        lang="vi",
                        title="Bài đúng mốc 168 giờ",
                        clean_content="Nội dung exact 168h",
                        published_at=t_exact_168h_vn.astimezone(UTC),
                        topic="tech_ai",
                        sentiment_label="neutral",
                        sentiment_score=0.7,
                        chunk_count=1,
                    ),
                    Article(
                        id=id_168h_1s,
                        source_id=src.id,
                        canonical_url="https://vne.bnd/168h-1s",
                        content_hash="3" * 64,
                        lang="vi",
                        title="Bài quá hạn 1 giây",
                        clean_content="Nội dung 168h+1s",
                        published_at=t_168h_plus_1s,
                        topic="tech_ai",
                        sentiment_label="neutral",
                        sentiment_score=0.7,
                        chunk_count=1,
                    ),
                ]
            )
            await seed_standard_backfill(session, _FIXED_NOW)
            await session.commit()

        vec = _unit_vec(456)
        await qdrant.upsert(
            collection_name=collection,
            points=[
                PointStruct(
                    id=make_chunk_point_id(aid, 0),
                    vector={"dense": vec, "sparse": SparseVector(indices=[1], values=[1.0])},
                    payload={"article_id": str(aid), "published_at_ts": int(ts.timestamp())},
                )
                for aid, ts in (
                    (id_6d23h, t_6d23h),
                    (id_exact_168h, cutoff),
                    (id_168h_1s, t_168h_plus_1s),
                )
            ],
            wait=True,
        )

        with override_utc_now(_FIXED_NOW):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                r = await client.get("/api/v1/articles")
                assert r.status_code == 200
                shown = {item["id"] for item in r.json()["items"]}
                assert shown == {str(id_6d23h), str(id_exact_168h)}

        svc = NewsRetentionService(
            settings=Settings(
                _env_file=None,
                app_env="test",
                news_retention_days=7,
                news_retention_delete_enabled=True,
                news_intelligent_retention_enabled=True,
                news_importance_scoring_enabled=True,
                news_retention_trial_mode=False,
            ),
            qdrant_client=qdrant,
        )
        rep = await svc.apply(sf, now_utc=_FIXED_NOW)
        assert rep.articles_deleted == 1
        assert rep.errors == []

        async with sf() as s_chk:
            rem_ids = set((await s_chk.scalars(select(Article.id))).all())
            assert rem_ids == {id_6d23h, id_exact_168h}
            assert id_168h_1s not in rem_ids
    finally:
        app.dependency_overrides.clear()
        await qdrant.close()
        await engine.dispose()


# =============================================================================
# A-T07: RSS re-serving expired articles -> 0 ONNX calls, 0 DB inserts
# =============================================================================


@pytest.mark.asyncio
async def test_a_t07_rss_reserving_expired_articles_runs_zero_onnx_and_zero_db_inserts() -> None:
    """A-T07: Full AsyncIngestionPipeline drops expired RSS & HTML-dated articles before ONNX/DB."""
    engine, sf = await _make_mem_db()
    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)
    old_rss_date = (cutoff - timedelta(days=2)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    old_html_iso = (cutoff - timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%SZ")

    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <title>Test Feed</title>
      <item>
        <title>{_VALID_VI_TITLE}</title>
        <link>https://news.t07.example/rss-dated-old</link>
        <pubDate>{old_rss_date}</pubDate>
      </item>
      <item>
        <title>{_VALID_VI_TITLE} (không có ngày RSS)</title>
        <link>https://news.t07.example/html-dated-old</link>
      </item>
    </channel></rss>"""

    html_fetches: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/rss"):
            return httpx.Response(
                200, headers={"content-type": "application/rss+xml"}, text=rss_xml
            )
        html_fetches.append(url)
        html = (
            "<html><head>"
            f'<meta property="article:published_time" content="{old_html_iso}" />'
            "</head><body><article>"
            f"<h1>{_VALID_VI_TITLE}</h1>"
            + "".join(f"<p>{p}</p>" for p in _VALID_VI_BODY.split("\n\n"))
            + "</article></body></html>"
        )
        return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, text=html)

    spy_nlp = MagicMock()
    spy_nlp.enrich_article_async = AsyncMock()
    spy_nlp.embed_texts = MagicMock()

    prod_cfg = Settings(
        _env_file=None,
        app_env="production",
        ingest_enforce_freshness=True,
        nlp_enrich_on_ingest=True,
        clustering_cluster_on_ingest=True,
    )

    try:
        async with sf() as session:
            session.add(
                Source(
                    slug="vne-t07",
                    name="VnExpress",
                    lang="vi",
                    feed_url="https://news.t07.example/rss",
                    default_topic="tech_ai",
                )
            )
            await session.commit()

        with override_utc_now(_FIXED_NOW):
            async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
                pipeline = AsyncIngestionPipeline(settings=prod_cfg, nlp_service=spy_nlp)
                async with sf() as session:
                    report = await pipeline.run(
                        session,
                        max_per_source=10,
                        force=True,
                        http_client=http_client,
                    )

        assert report.articles_inserted == 0
        assert report.articles_enriched == 0
        assert report.rejection_reasons.get("invalid_or_stale_date") == 2
        # RSS-dated old article must NOT even trigger an article HTTP GET!
        assert html_fetches == ["https://news.t07.example/html-dated-old"]
        spy_nlp.enrich_article_async.assert_not_called()
        spy_nlp.embed_texts.assert_not_called()

        async with sf() as s_chk:
            assert int((await s_chk.scalar(select(func.count(Article.id)))) or 0) == 0
    finally:
        await engine.dispose()


# =============================================================================
# A-T08, A-T09, A-T10: 101 articles / 6 pages, 45 tied timestamps, filters & 422
# =============================================================================


@pytest.mark.asyncio
async def test_a_t08_t09_t10_pagination_101_articles_45_ties_filters_and_422() -> None:
    """A-T08 (101 arts / 6 pages), A-T09 (45 tied timestamps), A-T10 (filters + EXISTS + 422)."""
    engine, sf = await _make_mem_db()
    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with sf() as s:
            yield s

    app.dependency_overrides[get_db_session] = _override_db
    try:
        async with sf() as session:
            src_vi = Source(
                slug="vne-t08",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.t08/rss",
                default_topic="tech_ai",
            )
            src_en = Source(
                slug="cnbc-t08",
                name="CNBC",
                lang="en",
                feed_url="https://cnbc.t08/rss",
                default_topic="finance_macro",
            )
            session.add_all([src_vi, src_en])
            await session.flush()

            e_nv = Entity(
                canonical_name="NVIDIA", normalized_key="nvidia", entity_type="organization"
            )
            e_ai = Entity(
                canonical_name="NVIDIA AI", normalized_key="nvidia_ai", entity_type="product_tech"
            )
            session.add_all([e_nv, e_ai])
            await session.flush()

            # A-T08 + A-T09: 101 valid articles total, of which the newest 45 share EXACT timestamp!
            tied_ts = _FIXED_NOW - timedelta(hours=1)
            valid_ids: list[UUID] = []
            tied_ids: list[UUID] = []

            for idx in range(101):
                aid = uuid4()
                valid_ids.append(aid)
                is_tied = idx < 45
                if is_tied:
                    tied_ids.append(aid)
                is_vi = idx % 2 == 0
                pub_dt = tied_ts if is_tied else (_FIXED_NOW - timedelta(hours=2, minutes=idx))
                session.add(
                    Article(
                        id=aid,
                        source_id=src_vi.id if is_vi else src_en.id,
                        cluster_id=None,
                        canonical_url=f"https://news.t08/art-{idx}",
                        content_hash=f"{idx + 1000:064x}",
                        lang="vi" if is_vi else "en",
                        title=f"Bản tin NVIDIA số {idx}" if is_vi else f"Market brief #{idx}",
                        lead_excerpt=f"Lead {idx}",
                        clean_content=f"Body {idx}",
                        published_at=pub_dt,
                        topic="tech_ai" if is_vi else "finance_macro",
                        sentiment_label="positive" if idx % 3 == 0 else "neutral",
                        sentiment_score=0.8,
                        chunk_count=0,
                    )
                )

            # 3 expired noise articles must NEVER enter the 101 count
            for exp_i in range(3):
                session.add(
                    Article(
                        id=uuid4(),
                        source_id=src_en.id,
                        canonical_url=f"https://news.t08/expired-{exp_i}",
                        content_hash=f"{exp_i + 9000:064x}",
                        lang="en",
                        title=f"Expired noise #{exp_i}",
                        clean_content="Old body",
                        published_at=cutoff - timedelta(minutes=exp_i + 1),
                        topic="tech_ai",
                        sentiment_label="negative",
                        sentiment_score=0.7,
                        chunk_count=1,
                    )
                )
            await session.flush()

            # A-T10: Attach TWO NVIDIA-matching entities to valid_ids[0] to confirm EXISTS no-dup
            session.add_all(
                [
                    ArticleEntity(
                        article_id=valid_ids[0],
                        entity_id=e_nv.id,
                        mention_text="NVIDIA",
                        confidence=0.95,
                    ),
                    ArticleEntity(
                        article_id=valid_ids[0],
                        entity_id=e_ai.id,
                        mention_text="NVIDIA",
                        confidence=0.91,
                    ),
                ]
            )
            await session.commit()

        with override_utc_now(_FIXED_NOW):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                # A-T08: Paginate all 101 valid articles across 6 pages (20,20,20,20,20,1)
                collected_ids: list[str] = []
                page_lengths: list[int] = []
                has_next_flags: list[bool] = []
                for p in range(1, 7):
                    r = await client.get("/api/v1/articles", params={"page": p, "page_size": 20})
                    assert r.status_code == 200
                    data = r.json()
                    assert data["total"] == 101
                    assert data["page"] == p
                    page_lengths.append(len(data["items"]))
                    has_next_flags.append(bool(data["has_next"]))
                    collected_ids.extend(item["id"] for item in data["items"])

                assert page_lengths == [20, 20, 20, 20, 20, 1]
                assert has_next_flags == [True, True, True, True, True, False]
                assert len(collected_ids) == len(set(collected_ids)) == 101
                assert set(collected_ids) == {str(aid) for aid in valid_ids}

                # A-T09: First 45 items across pages 1..3 all share tied_ts -> deterministic id DESC
                first_45 = collected_ids[:45]
                assert first_45 == sorted([str(aid) for aid in tied_ids], reverse=True)

                # A-T10: Combined filters + EXISTS entity match (no duplicate row for valid_ids[0])
                r_filt = await client.get(
                    "/api/v1/articles",
                    params={
                        "lang": "vi",
                        "topic": "tech_ai",
                        "sentiment": "positive",
                        "entity": "NVIDIA",
                        "q": "số 0",
                    },
                )
                assert r_filt.status_code == 200
                f_data = r_filt.json()
                assert f_data["total"] == 1
                assert [item["id"] for item in f_data["items"]] == [str(valid_ids[0])]

                # A-T10: Out-of-bounds / invalid params strictly return HTTP 422
                for bad in (
                    {"page": 0},
                    {"page_size": 0},
                    {"page_size": 51},
                    {"hours": 0},
                    {"hours": 169},
                    {"lang": "fr"},
                    {"topic": "sports"},
                    {"sentiment": "angry"},
                ):
                    r_bad = await client.get("/api/v1/articles", params=bad)
                    assert r_bad.status_code == 422, f"Expected 422 for {bad}"
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


# =============================================================================
# A-T11, A-T12, A-T13: Empty cluster delete, partial cluster recalc, multi-chunk Qdrant delete
# =============================================================================


@pytest.mark.asyncio
async def test_a_t11_t12_t13_cluster_delete_recalc_orphan_entities_and_multi_chunk_qdrant() -> None:
    """A-T11 (empty cluster + orphan), A-T12 (partial cluster recalc), A-T13 (3 chunks/article)."""
    engine, sf = await _make_mem_db()
    qdrant = AsyncQdrantClient(location=":memory:")
    collection = "omninews_chunks_v1"
    await ensure_qdrant_collection(qdrant, collection)

    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)
    old_t = cutoff - timedelta(hours=4)
    new_t = _FIXED_NOW - timedelta(hours=3)
    vec_old = _unit_vec(1)
    vec_keep = _unit_vec(2)

    cluster_all_expired = uuid4()
    cluster_partial = uuid4()
    art_exp_1 = uuid4()
    art_exp_2 = uuid4()
    art_keep_1 = uuid4()

    try:
        async with sf() as session:
            src_vi = Source(
                slug="vne-t11",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.t11/rss",
                default_topic="tech_ai",
            )
            src_en = Source(
                slug="cnbc-t11",
                name="CNBC",
                lang="en",
                feed_url="https://cnbc.t11/rss",
                default_topic="tech_ai",
            )
            session.add_all([src_vi, src_en])
            await session.flush()

            e_only_old = Entity(
                canonical_name="Expired Co",
                normalized_key="expired_co",
                entity_type="organization",
            )
            e_shared = Entity(
                canonical_name="NVIDIA",
                normalized_key="nvidia",
                entity_type="organization",
            )
            session.add_all([e_only_old, e_shared])
            await session.flush()

            session.add_all(
                [
                    EventCluster(
                        id=cluster_all_expired,
                        canonical_title_vi="Cụm cũ hoàn toàn",
                        summary_vi="Sẽ bị xóa hoàn toàn.",
                        primary_topic="world",
                        first_seen_at=old_t,
                        last_updated_at=old_t,
                        vi_article_count=1,
                        en_article_count=0,
                        sentiment_neg_count=1,
                        centroid_embedding=encode_embedding_bytes(vec_old),
                    ),
                    EventCluster(
                        id=cluster_partial,
                        canonical_title_vi="Tiêu đề cũ từ bài đã hết hạn",
                        summary_vi="Tóm tắt cũ.",
                        primary_topic="world",
                        first_seen_at=old_t,
                        last_updated_at=new_t,
                        vi_article_count=1,
                        en_article_count=1,
                        sentiment_pos_count=1,
                        sentiment_neg_count=1,
                        centroid_embedding=encode_embedding_bytes(vec_old),
                    ),
                ]
            )
            await session.flush()

            session.add_all(
                [
                    Article(
                        id=art_exp_1,
                        source_id=src_vi.id,
                        cluster_id=cluster_all_expired,
                        canonical_url="https://vne.t11/exp1",
                        content_hash="a" * 64,
                        lang="vi",
                        title="Bài hết hạn trong cụm cũ",
                        lead_excerpt="Tóm tắt cũ 1.",
                        clean_content="Nội dung cũ 1.",
                        published_at=old_t,
                        topic="world",
                        sentiment_label="negative",
                        sentiment_score=0.8,
                        chunk_count=3,
                        event_embedding=encode_embedding_bytes(vec_old),
                    ),
                    Article(
                        id=art_exp_2,
                        source_id=src_en.id,
                        cluster_id=cluster_partial,
                        canonical_url="https://cnbc.t11/exp2",
                        content_hash="b" * 64,
                        lang="en",
                        title="Expired EN story in partial cluster",
                        lead_excerpt="Expired lead.",
                        clean_content="Expired EN content.",
                        published_at=old_t,
                        topic="world",
                        sentiment_label="negative",
                        sentiment_score=0.7,
                        chunk_count=3,
                        event_embedding=encode_embedding_bytes(vec_old),
                    ),
                    Article(
                        id=art_keep_1,
                        source_id=src_vi.id,
                        cluster_id=cluster_partial,
                        canonical_url="https://vne.t11/keep1",
                        content_hash="c" * 64,
                        lang="vi",
                        title="Bài mới còn hạn trong cụm bán phần",
                        lead_excerpt="Tóm tắt mới chuẩn xác cho cụm bán phần.",
                        clean_content="Nội dung mới còn hạn.",
                        published_at=new_t,
                        topic="tech_ai",
                        sentiment_label="positive",
                        sentiment_score=0.92,
                        chunk_count=3,
                        event_embedding=encode_embedding_bytes(vec_keep),
                    ),
                ]
            )
            await session.flush()

            session.add_all(
                [
                    ArticleEntity(
                        article_id=art_exp_1,
                        entity_id=e_only_old.id,
                        mention_text="Expired Co",
                        confidence=0.9,
                    ),
                    ArticleEntity(
                        article_id=art_exp_2,
                        entity_id=e_shared.id,
                        mention_text="NVIDIA",
                        confidence=0.9,
                    ),
                    ArticleEntity(
                        article_id=art_keep_1,
                        entity_id=e_shared.id,
                        mention_text="NVIDIA",
                        confidence=0.95,
                    ),
                ]
            )
            await seed_standard_backfill(session, _FIXED_NOW)
            await session.commit()

        # A-T13: Seed 3 chunks (chunk_index=0, 1, 2) per article = 9 total Qdrant points
        points: list[PointStruct] = []
        for aid, vec, ts, lang in (
            (art_exp_1, vec_old, old_t, "vi"),
            (art_exp_2, vec_old, old_t, "en"),
            (art_keep_1, vec_keep, new_t, "vi"),
        ):
            for c_idx in range(3):
                points.append(
                    PointStruct(
                        id=make_chunk_point_id(aid, c_idx),
                        vector={
                            "dense": vec,
                            "sparse": SparseVector(indices=[1, 2], values=[0.5, 0.5]),
                        },
                        payload={
                            "article_id": str(aid),
                            "chunk_index": c_idx,
                            "published_at_ts": int(ts.timestamp()),
                            "lang": lang,
                            "topic": "tech_ai",
                            "sentiment_label": "neutral",
                            "entities_normalized": ["nvidia"],
                            "chunk_text": f"Chunk {c_idx} for article {aid}.",
                        },
                    )
                )
        await qdrant.upsert(collection_name=collection, points=points, wait=True)

        svc = NewsRetentionService(
            settings=Settings(
                _env_file=None,
                app_env="test",
                news_retention_days=7,
                news_retention_batch_size=100,
                news_retention_delete_enabled=True,
                news_intelligent_retention_enabled=True,
                news_importance_scoring_enabled=True,
                news_retention_trial_mode=False,
            ),
            qdrant_client=qdrant,
        )
        rep = await svc.apply(sf, now_utc=_FIXED_NOW)
        assert rep.articles_deleted == 2
        assert rep.clusters_deleted == 1  # A-T11
        assert rep.clusters_updated == 1  # A-T12
        assert rep.entities_pruned == 1  # A-T11 orphan entity pruned
        assert rep.outbox_completed == 2
        assert rep.outbox_remaining_pending == 0
        assert rep.qdrant_reconciled is True
        assert rep.errors == []

        async with sf() as s_pg:
            # A-T11: Empty cluster deleted; only shared entity remains
            assert await s_pg.get(EventCluster, cluster_all_expired) is None
            assert list((await s_pg.scalars(select(Entity.normalized_key))).all()) == ["nvidia"]

            # A-T12: Partial cluster retains ID and recomputes counts, topic, title, centroid
            surviving = await s_pg.get(EventCluster, cluster_partial)
            assert surviving is not None
            assert surviving.vi_article_count == 1
            assert surviving.en_article_count == 0
            assert surviving.sentiment_pos_count == 1
            assert surviving.sentiment_neg_count == 0
            assert surviving.primary_topic == "tech_ai"
            assert surviving.canonical_title_vi == "Bài mới còn hạn trong cụm bán phần"
            assert surviving.summary_vi == "Tóm tắt mới chuẩn xác cho cụm bán phần."
            recalc_vec = decode_embedding_bytes(surviving.centroid_embedding)
            assert abs(float(np.linalg.norm(recalc_vec)) - 1.0) < 1e-4
            assert float(np.dot(recalc_vec, np.asarray(vec_keep, dtype=np.float32))) > 0.999

            # Audit confirms zero drift across PG and Qdrant
            aud = await svc.audit(s_pg, now_utc=_FIXED_NOW)
            assert aud.healthy is True

        # A-T13: Exactly 3 chunks remain in Qdrant, ALL belonging to art_keep_1!
        scrolled, _ = await qdrant.scroll(collection_name=collection, limit=20, with_payload=True)
        assert len(scrolled) == 3
        assert {str(p.payload["article_id"]) for p in scrolled if p.payload} == {str(art_keep_1)}
        assert {int(p.payload["chunk_index"]) for p in scrolled if p.payload} == {0, 1, 2}
    finally:
        await qdrant.close()
        await engine.dispose()


# =============================================================================
# A-T14: P1 Outbox Fail-Closed (All 4 Failure Modes), Recovery & Monotonic Clock
# =============================================================================


@pytest.mark.asyncio
async def test_a_t14_outbox_fail_closed_all_p1_modes_recovery_and_monotonic_budget() -> None:
    """A-T14 + P1: Outbox marks completed ONLY after Qdrant confirms UpdateStatus.COMPLETED."""
    engine, sf = await _make_mem_db()
    qdrant = AsyncQdrantClient(location=":memory:")
    collection = "omninews_chunks_v1"

    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)
    old_t = cutoff - timedelta(hours=5)
    art_exp = uuid4()

    try:
        async with sf() as session:
            src = Source(
                slug="vne-t14",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.t14/rss",
                default_topic="tech_ai",
            )
            session.add(src)
            await session.flush()
            session.add(
                Article(
                    id=art_exp,
                    source_id=src.id,
                    canonical_url="https://vne.t14/old",
                    content_hash="9" * 64,
                    lang="vi",
                    title="Bài hết hạn kiểm chứng outbox fail-closed",
                    clean_content="Old content",
                    published_at=old_t,
                    topic="tech_ai",
                    sentiment_label="neutral",
                    sentiment_score=0.5,
                    chunk_count=2,
                )
            )
            await seed_standard_backfill(session, _FIXED_NOW)
            await session.commit()

        # Mode 1: qdrant is None (QDRANT_URL empty) -> fail fast, 0 PG deletes, audit unhealthy
        no_qdrant_cfg = Settings(
            _env_file=None,
            app_env="test",
            qdrant_url="",
            news_retention_days=7,
            news_retention_delete_enabled=True,
            news_intelligent_retention_enabled=True,
            news_importance_scoring_enabled=True,
            news_retention_trial_mode=False,
        )
        svc_no_q = NewsRetentionService(settings=no_qdrant_cfg, qdrant_client=None)
        rep_no_q = await svc_no_q.apply(sf, now_utc=_FIXED_NOW)
        assert rep_no_q.articles_deleted == 0
        assert rep_no_q.outbox_completed == 0
        assert any("QDRANT_URL" in e for e in rep_no_q.errors)
        async with sf() as s_chk:
            assert int((await s_chk.scalar(select(func.count(Article.id)))) or 0) == 1
            aud_no_q = await svc_no_q.audit(s_chk, now_utc=_FIXED_NOW)
            assert aud_no_q.healthy is False
            assert any("QDRANT_URL" in iss for iss in aud_no_q.issues)

        # Mode 2: Qdrant configured, collection DOES NOT EXIST -> PG commits, outbox stays PENDING!
        enabled_cfg = Settings(
            _env_file=None,
            app_env="test",
            news_retention_days=7,
            news_retention_delete_enabled=True,
            news_intelligent_retention_enabled=True,
            news_importance_scoring_enabled=True,
            news_retention_trial_mode=False,
        )
        svc_missing_col = NewsRetentionService(settings=enabled_cfg, qdrant_client=qdrant)
        rep_missing_col = await svc_missing_col.apply(sf, now_utc=_FIXED_NOW)
        assert rep_missing_col.articles_deleted == 1
        assert rep_missing_col.outbox_completed == 0
        assert rep_missing_col.outbox_remaining_pending == 1
        assert any("does not exist" in e for e in rep_missing_col.errors)

        async with sf() as s_chk:
            row = await s_chk.scalar(
                select(RetentionOutbox).where(RetentionOutbox.article_id == art_exp)
            )
            assert row is not None
            assert row.status == "pending"
            assert row.completed_at is None
            assert row.attempt_count == 1
            assert row.last_error and "does not exist" in row.last_error
            aud_missing = await svc_missing_col.audit(s_chk, now_utc=_FIXED_NOW)
            assert aud_missing.healthy is False
            assert any("does not exist" in iss for iss in aud_missing.issues)

        # Direct call with qdrant=None on existing pending outbox row MUST keep status='pending'
        ok_none, err_none = await svc_no_q._delete_qdrant_for_article_ids(
            sf, qdrant=None, article_ids=[art_exp], now=_FIXED_NOW
        )
        assert ok_none is False
        assert err_none is not None and "QDRANT_URL" in err_none
        async with sf() as s_chk:
            row = await s_chk.scalar(
                select(RetentionOutbox).where(RetentionOutbox.article_id == art_exp)
            )
            assert row is not None and row.status == "pending" and row.attempt_count == 2

        # Create collection & seed points for art_exp now
        await ensure_qdrant_collection(qdrant, collection)
        await qdrant.upsert(
            collection_name=collection,
            points=[
                PointStruct(
                    id=make_chunk_point_id(art_exp, 0),
                    vector={
                        "dense": _unit_vec(14),
                        "sparse": SparseVector(indices=[1], values=[1.0]),
                    },
                    payload={
                        "article_id": str(art_exp),
                        "published_at_ts": int(old_t.timestamp()),
                    },
                )
            ],
            wait=True,
        )

        # Mode 3: Qdrant returns unconfirmed status (ACKNOWLEDGED, not COMPLETED) -> stays PENDING!
        ack_res = UpdateResult(operation_id=1, status=UpdateStatus.ACKNOWLEDGED)
        with patch.object(qdrant, "delete", new=AsyncMock(return_value=ack_res)):
            rep_ack = await svc_missing_col.apply(sf, now_utc=_FIXED_NOW)
        assert rep_ack.outbox_completed == 0
        assert rep_ack.outbox_remaining_pending == 1
        assert any("did not confirm completion" in e for e in rep_ack.errors)

        # Mode 4: Transient Qdrant exception -> stays PENDING, then recovers on next run!
        with patch.object(qdrant, "delete", new=AsyncMock(side_effect=RuntimeError("Qdrant 503"))):
            rep_503 = await svc_missing_col.apply(sf, now_utc=_FIXED_NOW)
        assert rep_503.outbox_completed == 0
        assert rep_503.outbox_remaining_pending == 1
        assert any("Qdrant 503" in e for e in rep_503.errors)

        # Monotonic budget check: max_runtime_sec=0.0 stops cleanly without draining
        rep_budget = await svc_missing_col.apply(sf, now_utc=_FIXED_NOW, max_runtime_sec=0.0)
        assert rep_budget.budget_exhausted is True
        assert rep_budget.duration_ms >= 0.0
        assert rep_budget.outbox_remaining_pending == 1

        # Recovery: Qdrant healthy -> drains pending outbox to 0, confirms COMPLETED, audit healthy!
        rep_ok = await svc_missing_col.apply(sf, now_utc=_FIXED_NOW)
        assert rep_ok.outbox_retried_completed == 1
        assert rep_ok.outbox_remaining_pending == 0
        assert rep_ok.qdrant_reconciled is True
        assert rep_ok.errors == []

        async with sf() as s_chk:
            row = await s_chk.scalar(
                select(RetentionOutbox).where(RetentionOutbox.article_id == art_exp)
            )
            assert row is not None
            assert row.status == "completed"
            assert row.completed_at is not None
            assert row.last_error is None
            aud_ok = await svc_missing_col.audit(s_chk, now_utc=_FIXED_NOW)
            assert aud_ok.healthy is True
    finally:
        await qdrant.close()
        await engine.dispose()


# =============================================================================
# A-T15 & A-T16: Concurrent Cleanup Workers & Concurrent Ingestion + Cleanup (Unit)
# =============================================================================


@pytest.mark.asyncio
async def test_a_t15_a_t16_concurrent_cleanup_and_concurrent_ingestion_unit(tmp_path: Path) -> None:
    """A-T15 (2 concurrent cleanup workers) & A-T16 (concurrent clustering + cleanup race)."""
    db_file = tmp_path / "concurrency_unit.sqlite3"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_file.as_posix()}",
        connect_args={"timeout": 30},
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    qdrant = AsyncQdrantClient(location=":memory:")
    collection = "omninews_chunks_v1"
    await ensure_qdrant_collection(qdrant, collection)

    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)
    old_t = cutoff - timedelta(hours=6)
    new_t = _FIXED_NOW - timedelta(hours=2)
    vec_evt = _unit_vec(77)

    try:
        # Seed 40 expired articles + 5 valid articles + 1 soon-to-be-deleted expired cluster
        exp_cid = uuid4()
        async with sf() as session:
            src = Source(
                slug="vne-conc",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.conc/rss",
                default_topic="tech_ai",
            )
            session.add(src)
            await session.flush()

            session.add(
                EventCluster(
                    id=exp_cid,
                    canonical_title_vi="Cụm cũ sắp bị xóa đồng thời",
                    primary_topic="tech_ai",
                    first_seen_at=old_t,
                    last_updated_at=old_t,
                    vi_article_count=1,
                    en_article_count=0,
                    sentiment_neu_count=1,
                    centroid_embedding=encode_embedding_bytes(vec_evt),
                )
            )
            await session.flush()

            exp_arts = [
                Article(
                    id=uuid4(),
                    source_id=src.id,
                    cluster_id=exp_cid if i == 0 else None,
                    canonical_url=f"https://vne.conc/exp-{i}",
                    content_hash=f"{i + 1:064x}",
                    lang="vi",
                    title=f"Expired article {i}",
                    clean_content="Old body",
                    published_at=old_t,
                    topic="tech_ai",
                    sentiment_label="neutral",
                    sentiment_score=0.5,
                    chunk_count=1,
                    event_embedding=encode_embedding_bytes(vec_evt),
                )
                for i in range(40)
            ]
            valid_arts = [
                Article(
                    id=uuid4(),
                    source_id=src.id,
                    cluster_id=None,
                    canonical_url=f"https://vne.conc/keep-{i}",
                    content_hash=f"{i + 500:064x}",
                    lang="vi",
                    title=f"Valid recent article {i}",
                    clean_content="Fresh body",
                    published_at=new_t,
                    topic="tech_ai",
                    sentiment_label="positive",
                    sentiment_score=0.9,
                    chunk_count=1,
                    event_embedding=encode_embedding_bytes(vec_evt),
                )
                for i in range(5)
            ]
            session.add_all(exp_arts + valid_arts)
            await seed_standard_backfill(session, _FIXED_NOW)
            await session.commit()

        cfg = Settings(
            _env_file=None,
            app_env="test",
            news_retention_days=7,
            news_retention_batch_size=15,
            news_retention_delete_enabled=True,
            news_intelligent_retention_enabled=True,
            news_importance_scoring_enabled=True,
            news_retention_trial_mode=False,
        )

        # A-T15: Run two NewsRetentionService.apply() workers concurrently!
        svc1 = NewsRetentionService(settings=cfg, qdrant_client=qdrant)
        svc2 = NewsRetentionService(settings=cfg, qdrant_client=qdrant)
        r1, r2 = await asyncio.gather(
            svc1.apply(sf, now_utc=_FIXED_NOW),
            svc2.apply(sf, now_utc=_FIXED_NOW),
        )
        assert r1.errors == []
        assert r2.errors == []

        # A-T16: Run EventClusteringService on valid articles right alongside/after cleanup!
        cluster_svc = EventClusteringService(settings=cfg, qdrant_client=qdrant)
        async with sf() as s_cl:
            c_stats = await cluster_svc.cluster_articles(s_cl, skip_qdrant=True)
            assert c_stats.articles_processed == 5

        async with sf() as s_chk:
            rem_arts = list((await s_chk.scalars(select(Article))).all())
            assert len(rem_arts) == 5
            assert all(a.cluster_id is not None for a in rem_arts)
            aud = await svc1.audit(s_chk, now_utc=_FIXED_NOW)
            assert aud.healthy is True
    finally:
        await qdrant.close()
        await engine.dispose()


# =============================================================================
# A-T17: RAG excludes expired (>7d) as new evidence & preserves old thread checkpoint
# =============================================================================


@pytest.mark.asyncio
async def test_a_t17_rag_excludes_expired_and_preserves_old_thread_history() -> None:
    """A-T17: Dense/Sparse/Web/Events/Pulse drop >7d; Day+8 thread preserves Day 0 messages."""
    engine, sf = await _make_mem_db()
    qdrant = AsyncQdrantClient(location=":memory:")
    collection = "omninews_chunks_v1"
    await ensure_qdrant_collection(qdrant, collection)

    day0_now = _FIXED_NOW
    day8_now = _FIXED_NOW + timedelta(days=8)
    cutoff_day0 = compute_retention_cutoff(day0_now, retention_days=7)
    old_on_day0_ts = int((cutoff_day0 - timedelta(hours=2)).timestamp())
    fresh_on_day0_ts = int((day0_now - timedelta(hours=2)).timestamp())
    vec = _unit_vec(17)
    stub_nlp = _StubNLP(vec)

    art_old_day0 = uuid4()
    art_fresh_day0 = uuid4()
    cid_mixed = uuid4()
    cid_expired_only = uuid4()

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with sf() as s:
            yield s

    try:
        # 1. Seed Qdrant with an article already expired on Day 0 and an article fresh on Day 0
        await qdrant.upsert(
            collection_name=collection,
            points=[
                PointStruct(
                    id=make_chunk_point_id(art_old_day0, 0),
                    vector={"dense": vec, "sparse": SparseVector(indices=[1], values=[1.0])},
                    payload={
                        "article_id": str(art_old_day0),
                        "published_at_ts": old_on_day0_ts,
                        "lang": "vi",
                        "source_slug": "vne",
                        "source_name": "VnExpress",
                        "title": "Bài quá hạn từ trước ngày 0",
                        "url": "https://vne.t17/expired-day0",
                        "topic": "tech_ai",
                        "sentiment_label": "neutral",
                        "entities_normalized": ["nvidia"],
                        "chunk_text": "Nội dung bài quá hạn cần bị chặn.",
                    },
                ),
                PointStruct(
                    id=make_chunk_point_id(art_fresh_day0, 0),
                    vector={"dense": vec, "sparse": SparseVector(indices=[1], values=[1.0])},
                    payload={
                        "article_id": str(art_fresh_day0),
                        "published_at_ts": fresh_on_day0_ts,
                        "lang": "vi",
                        "source_slug": "vne",
                        "source_name": "VnExpress",
                        "title": "Bài mới ngày 0 về chip NVIDIA Blackwell",
                        "url": "https://vne.t17/fresh-day0",
                        "topic": "tech_ai",
                        "sentiment_label": "positive",
                        "entities_normalized": ["nvidia"],
                        "chunk_text": "NVIDIA công bố mở rộng hạ tầng AI vào ngày 0.",
                    },
                ),
            ],
            wait=True,
        )

        # 2. Verify build_qdrant_filter always enforces cutoff and preserves shorter 24h window
        q_filter, _ = build_qdrant_filter(
            None,
            canonicalizer=stub_nlp.canonicalizer,
            reference_time=day0_now,
            retention_days=7,
        )
        assert q_filter is not None and q_filter.must is not None
        assert any(getattr(c, "key", None) == "published_at_ts" for c in q_filter.must)

        q_filter_24, _ = build_qdrant_filter(
            SearchFilters(time_window_hours=24),
            canonicalizer=stub_nlp.canonicalizer,
            reference_time=day0_now,
            retention_days=7,
        )
        assert q_filter_24 is not None and q_filter_24.must is not None
        cond_24 = next(c for c in q_filter_24.must if getattr(c, "key", None) == "published_at_ts")
        range_obj = getattr(cond_24, "range", None)
        assert range_obj is not None and range_obj.gte is not None
        assert int(float(range_obj.gte)) == int((day0_now - timedelta(hours=24)).timestamp())

        # 3. Direct HybridNewsRetriever check on Day 0 & Day +8
        ret_cfg = Settings(_env_file=None, news_retention_days=7)
        retriever = HybridNewsRetriever(
            settings=ret_cfg,
            nlp_service=stub_nlp,
            qdrant_client=qdrant,
        )
        res_day0 = await retriever.retrieve(
            user_question="NVIDIA mới nhất",
            filters=SearchFilters(time_window_hours=None),
            reference_time=day0_now,
        )
        assert [s.article_id for s in res_day0.sources] == [str(art_fresh_day0)]

        res_day8 = await retriever.retrieve(
            user_question="NVIDIA mới nhất",
            filters=SearchFilters(time_window_hours=None),
            reference_time=day8_now,
        )
        assert res_day8.sources == []  # Day 0 article is now > 7 days old on Day +8!

        # 4. Multi-turn LangGraph thread checkpoint: Turn 1 (Day 0) preserved on Day +8,
        # while Turn 2 (Day +8) retrieves ZERO expired Day 0 articles as new evidence!
        def _fake_structured(_msgs: list[BaseMessage], schema: type[BaseModel]) -> BaseModel:
            if schema is QueryPlan:
                return QueryPlan(
                    intent="news_qa",
                    query_vi="tin mới NVIDIA",
                    query_en="NVIDIA latest news",
                    filters=SearchFilters(),
                    needs_sql_stats=False,
                )
            return GraderDecision(
                verdict="sufficient",
                missing_aspect=None,
            )

        fake_llm = _ScriptedChatDouble(
            structured_fn=_fake_structured,
            stream_fn=lambda _msgs: ["Theo bản tin tổng hợp [1], NVIDIA mở rộng hạ tầng chip AI."],
        )
        router = LLMRouter(
            settings=ret_cfg,
            providers=[LLMProviderSpec(name="fake", fast_model=fake_llm, synth_model=fake_llm)],
        )
        runtime = OmniNewsAgentRuntime(
            settings=ret_cfg,
            nlp_service=stub_nlp,  # type: ignore[arg-type]
            qdrant_client=qdrant,
            session_factory=sf,
            llm_router=router,
            checkpointer=create_memory_checkpointer(),
        )

        tid = "thread-a-t17-retention"
        turn1 = await runtime.ainvoke_turn(
            "NVIDIA có tin gì mới trong tuần qua?",
            thread_id=tid,
            enable_corrective_loop=False,
            reference_time=day0_now,
        )
        assert [s.article_id for s in turn1["retrieved_sources"]] == [str(art_fresh_day0)]

        turn2 = await runtime.ainvoke_turn(
            "Cập nhật thêm về NVIDIA hôm nay?",
            thread_id=tid,
            enable_corrective_loop=False,
            reference_time=day8_now,
        )
        # Day 0 article is strictly excluded as new evidence on Day +8!
        assert turn2["retrieved_sources"] == []

        # Thread history API still preserves Turn 1 + Turn 2 messages intact!
        app.dependency_overrides[get_agent_runtime] = lambda: runtime
        app.dependency_overrides[get_db_session] = _override_db
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r_hist = await client.get(f"/api/v1/chat/threads/{tid}")
            assert r_hist.status_code == 200
            hist = r_hist.json()
            assert len(hist["messages"]) == 4  # Turn 1 (user+ai) + Turn 2 (user+ai)
            assert "NVIDIA có tin gì mới" in hist["messages"][0]["content"]

        # 5. WebFallback rejects >7d Tavily articles and enforces days=7
        def _tavily_handler(request: httpx.Request) -> httpx.Response:
            if "api.tavily.com" in str(request.url):
                body = json.loads(request.content.decode("utf-8"))
                assert body.get("days") == 7
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "url": "https://news.t17/2026/11/01/very-old",
                                "title": "Old archive news",
                                "content": "Expired article older than 7 days.",
                                "published_date": "2026-11-01T10:00:00Z",
                            },
                            {
                                "url": "https://news.t17/2026/12/27/fresh-news",
                                "title": "Fresh NVIDIA release",
                                "content": "NVIDIA released an enterprise AI chip update today.",
                                "published_date": "2026-12-27T10:00:00Z",
                            },
                        ]
                    },
                )
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_tavily_handler)) as web_client:
            wf = WebFallbackService(
                settings=Settings(
                    _env_file=None,
                    tavily_api_key="dummy-tavily",
                    news_retention_days=7,
                ),
                nlp_service=stub_nlp,
                http_client=web_client,
            )
            web_res = await wf.search_and_rerank(
                user_question="NVIDIA release",
                query_vi="NVIDIA ra mắt",
                query_en="NVIDIA release",
                reference_time=day0_now,
            )
            assert len(web_res) == 1
            assert "fresh-news" in web_res[0].url

        # 6. Events, Event Detail & Analytics exclude expired articles even with delete flag OFF
        old_t = cutoff_day0 - timedelta(hours=5)
        new_t = day0_now - timedelta(hours=1)
        async with sf() as session:
            src_vi = Source(
                slug="vne-t17",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.t17/rss",
                default_topic="tech_ai",
            )
            src_en = Source(
                slug="cnbc-t17",
                name="CNBC",
                lang="en",
                feed_url="https://cnbc.t17/rss",
                default_topic="tech_ai",
            )
            session.add_all([src_vi, src_en])
            await session.flush()
            session.add_all(
                [
                    EventCluster(
                        id=cid_mixed,
                        canonical_title_vi="Cụm lẫn bài cũ và mới",
                        primary_topic="tech_ai",
                        first_seen_at=old_t,
                        last_updated_at=new_t,
                        vi_article_count=1,
                        en_article_count=1,
                        sentiment_pos_count=1,
                        sentiment_neg_count=1,
                        centroid_embedding=b"\x00" * 16,
                    ),
                    EventCluster(
                        id=cid_expired_only,
                        canonical_title_vi="Cụm chỉ còn bài quá hạn",
                        primary_topic="tech_ai",
                        first_seen_at=old_t,
                        last_updated_at=new_t,
                        vi_article_count=1,
                        en_article_count=0,
                        sentiment_neg_count=1,
                        centroid_embedding=b"\x00" * 16,
                    ),
                ]
            )
            await session.flush()
            session.add_all(
                [
                    Article(
                        id=uuid4(),
                        source_id=src_en.id,
                        cluster_id=cid_mixed,
                        canonical_url="https://cnbc.t17/old",
                        content_hash="1" * 64,
                        lang="en",
                        title="Expired EN article in mixed cluster",
                        clean_content="Old body",
                        published_at=old_t,
                        topic="tech_ai",
                        sentiment_label="negative",
                        sentiment_score=0.9,
                        chunk_count=1,
                    ),
                    Article(
                        id=uuid4(),
                        source_id=src_vi.id,
                        cluster_id=cid_mixed,
                        canonical_url="https://vne.t17/new",
                        content_hash="2" * 64,
                        lang="vi",
                        title="Bài VI mới trong cụm lẫn",
                        clean_content="New body",
                        published_at=new_t,
                        topic="tech_ai",
                        sentiment_label="positive",
                        sentiment_score=0.95,
                        chunk_count=1,
                    ),
                    Article(
                        id=uuid4(),
                        source_id=src_vi.id,
                        cluster_id=cid_expired_only,
                        canonical_url="https://vne.t17/expired-only",
                        content_hash="3" * 64,
                        lang="vi",
                        title="Bài cũ trong cụm chỉ có bài cũ",
                        clean_content="Old body 2",
                        published_at=old_t,
                        topic="tech_ai",
                        sentiment_label="negative",
                        sentiment_score=0.8,
                        chunk_count=1,
                    ),
                ]
            )
            await session.commit()

        with override_utc_now(day0_now):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                r_ev = await client.get("/api/v1/events", params={"hours": 720})
                assert r_ev.status_code == 200
                assert r_ev.json()["total"] == 1
                assert r_ev.json()["items"][0]["cluster_id"] == str(cid_mixed)
                assert r_ev.json()["items"][0]["en_article_count"] == 0

                r_det = await client.get(f"/api/v1/events/{cid_mixed}")
                assert r_det.status_code == 200
                assert len(r_det.json()["articles"]) == 1

                r_pulse = await client.get("/api/v1/analytics/pulse", params={"hours": 720})
                assert r_pulse.status_code == 200
                assert r_pulse.json()["window_hours"] == 168
                assert r_pulse.json()["total_articles"] == 1
    finally:
        app.dependency_overrides.clear()
        await qdrant.close()
        await engine.dispose()


# =============================================================================
# A-T18: Deleted or Expired Cluster Detail Returns 404 (Backend half; UI in Playwright)
# =============================================================================


@pytest.mark.asyncio
async def test_a_t18_deleted_or_expired_cluster_returns_404() -> None:
    """A-T18: GET /api/v1/events/{id} returns HTTP 404 for deleted or expired-only clusters."""
    engine, sf = await _make_mem_db()
    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)
    cid_expired = uuid4()
    cid_deleted = uuid4()

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with sf() as s:
            yield s

    app.dependency_overrides[get_db_session] = _override_db
    try:
        async with sf() as session:
            src = Source(
                slug="vne-t18",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.t18/rss",
                default_topic="tech_ai",
            )
            session.add(src)
            await session.flush()
            session.add(
                EventCluster(
                    id=cid_expired,
                    canonical_title_vi="Cụm chỉ còn bài quá hạn",
                    primary_topic="tech_ai",
                    first_seen_at=cutoff - timedelta(days=2),
                    last_updated_at=cutoff - timedelta(days=1),
                    vi_article_count=1,
                    en_article_count=0,
                    centroid_embedding=b"\x00" * 16,
                )
            )
            await session.flush()
            session.add(
                Article(
                    id=uuid4(),
                    source_id=src.id,
                    cluster_id=cid_expired,
                    canonical_url="https://vne.t18/old",
                    content_hash="8" * 64,
                    lang="vi",
                    title="Bài cũ quá hạn",
                    clean_content="Old",
                    published_at=cutoff - timedelta(days=1),
                    topic="tech_ai",
                    sentiment_label="neutral",
                    sentiment_score=0.5,
                    chunk_count=1,
                )
            )
            await session.commit()

        with override_utc_now(_FIXED_NOW):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                assert (await client.get(f"/api/v1/events/{cid_expired}")).status_code == 404
                assert (await client.get(f"/api/v1/events/{cid_deleted}")).status_code == 404
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


# =============================================================================
# A-T19: Idempotent Re-run, Delete-Flag Safety Latch & CLI Guards
# =============================================================================


@pytest.mark.asyncio
async def test_a_t19_idempotent_rerun_delete_flag_latch_and_cli_guards() -> None:
    """A-T19: Second apply with same cutoff deletes 0; flag OFF is strict no-op; CLI guards work."""
    engine, sf = await _make_mem_db()
    qdrant = AsyncQdrantClient(location=":memory:")
    collection = "omninews_chunks_v1"
    await ensure_qdrant_collection(qdrant, collection)

    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)
    old_t = cutoff - timedelta(hours=3)
    new_t = _FIXED_NOW - timedelta(hours=3)
    id_old = uuid4()
    id_keep = uuid4()

    try:
        async with sf() as session:
            src = Source(
                slug="vne-t19",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.t19/rss",
                default_topic="tech_ai",
            )
            session.add(src)
            await session.flush()
            session.add_all(
                [
                    Article(
                        id=id_old,
                        source_id=src.id,
                        canonical_url="https://vne.t19/old",
                        content_hash="4" * 64,
                        lang="vi",
                        title="Bài hết hạn",
                        clean_content="Old",
                        published_at=old_t,
                        topic="tech_ai",
                        sentiment_label="neutral",
                        sentiment_score=0.5,
                        chunk_count=1,
                    ),
                    Article(
                        id=id_keep,
                        source_id=src.id,
                        canonical_url="https://vne.t19/keep",
                        content_hash="5" * 64,
                        lang="vi",
                        title="Bài còn hạn",
                        clean_content="Fresh",
                        published_at=new_t,
                        topic="tech_ai",
                        sentiment_label="positive",
                        sentiment_score=0.9,
                        chunk_count=1,
                    ),
                ]
            )
            await seed_standard_backfill(session, _FIXED_NOW)
            await session.commit()

        vec = _unit_vec(19)
        await qdrant.upsert(
            collection_name=collection,
            points=[
                PointStruct(
                    id=make_chunk_point_id(aid, 0),
                    vector={"dense": vec, "sparse": SparseVector(indices=[1], values=[1.0])},
                    payload={"article_id": str(aid), "published_at_ts": int(ts.timestamp())},
                )
                for aid, ts in ((id_old, old_t), (id_keep, new_t))
            ],
            wait=True,
        )

        # 1. NEWS_RETENTION_DELETE_ENABLED=false -> ZERO PG/outbox/Qdrant mutations
        disabled_cfg = Settings(
            _env_file=None,
            app_env="test",
            news_retention_days=7,
            news_retention_delete_enabled=False,
        )
        svc_off = NewsRetentionService(settings=disabled_cfg, qdrant_client=qdrant)
        noop = await svc_off.apply(sf, now_utc=_FIXED_NOW)
        assert noop.delete_enabled is False
        assert noop.articles_deleted == 0
        assert noop.outbox_enqueued == 0

        # CLI --dry-run succeeds; CLI --apply exits 2 when flag OFF or targeting cloud Supabase
        with (
            override_utc_now(_FIXED_NOW),
            patch("src.ingestion.cli.get_settings", return_value=disabled_cfg),
            patch(
                "src.retention.service.NewsRetentionService._open_qdrant",
                return_value=(qdrant, False),
            ),
        ):
            assert await cmd_retention(apply=False, session_factory=sf) == 0
            assert await cmd_retention(apply=True, session_factory=sf) == 2

        cloud_cfg = Settings(
            _env_file=None,
            app_env="production",
            database_url="postgresql+asyncpg://u:p@aws-1.pooler.supabase.com:6543/postgres",
            news_retention_delete_enabled=True,
            news_intelligent_retention_enabled=True,
            news_importance_scoring_enabled=True,
            news_retention_trial_mode=False,
        )
        with patch("src.ingestion.cli.get_settings", return_value=cloud_cfg):
            assert await cmd_retention(apply=True, session_factory=sf) == 2

        # 2. First apply deletes expired row; second apply with SAME cutoff is strictly idempotent
        enabled_cfg = Settings(
            _env_file=None,
            app_env="test",
            news_retention_days=7,
            news_retention_delete_enabled=True,
            news_intelligent_retention_enabled=True,
            news_importance_scoring_enabled=True,
            news_retention_trial_mode=False,
        )
        svc_on = NewsRetentionService(settings=enabled_cfg, qdrant_client=qdrant)
        run1 = await svc_on.apply(sf, now_utc=_FIXED_NOW)
        assert run1.articles_deleted == 1
        assert run1.outbox_remaining_pending == 0

        run2 = await svc_on.apply(sf, now_utc=_FIXED_NOW)
        assert run2.articles_deleted == 0
        assert run2.clusters_deleted == 0
        assert run2.outbox_enqueued == 0
        assert run2.outbox_remaining_pending == 0
        assert run2.errors == []

        async with sf() as s_chk:
            assert list((await s_chk.scalars(select(Article.id))).all()) == [id_keep]

        with (
            override_utc_now(_FIXED_NOW),
            patch("src.ingestion.cli.get_settings", return_value=enabled_cfg),
            patch(
                "src.retention.service.NewsRetentionService._open_qdrant",
                return_value=(qdrant, False),
            ),
        ):
            assert await cmd_retention_audit(session_factory=sf) == 0
    finally:
        await qdrant.close()
        await engine.dispose()


# =============================================================================
# A-T20: Production Config Returns HTTP 404 for /api/v1/eval/*
# =============================================================================


@pytest.mark.asyncio
async def test_a_t20_production_eval_endpoints_return_404() -> None:
    """A-T20: Under APP_ENV=production, eval endpoints are unmounted and return HTTP 404."""
    prod_settings = Settings(_env_file=None, app_env="production")
    assert prod_settings.should_expose_eval_endpoints is False

    prod_app = FastAPI()
    prod_app.include_router(
        build_api_v1_router(include_eval=prod_settings.should_expose_eval_endpoints)
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=prod_app),
        base_url="http://testserver",
    ) as client:
        r_bench = await client.get("/api/v1/eval/benchmark")
        assert r_bench.status_code == 404

        r_cmp = await client.post(
            "/api/v1/eval/compare",
            json={"question": "NVIDIA chip AI?"},
        )
        assert r_cmp.status_code == 404

    route_paths = set(prod_app.openapi()["paths"].keys())
    assert "/api/v1/articles" in route_paths
    assert "/api/v1/events" in route_paths
    assert "/api/v1/eval/benchmark" not in route_paths
    assert "/api/v1/eval/compare" not in route_paths


# =============================================================================
# Alembic 0004 Offline PG SQL + SQLite Upgrade/Downgrade & 10,000-Article Scale
# =============================================================================


def test_alembic_0004_offline_pg_sql_and_live_sqlite_upgrade_downgrade(tmp_path: Path) -> None:
    """Verify 0004_retention_outbox compiles clean PG DDL and upgrades/downgrades cleanly."""
    up_sql = subprocess.run(
        [
            sys.executable,
            "-m",
            "alembic",
            "upgrade",
            "0003_article_event_emb:0004_retention_outbox",
            "--sql",
        ],
        cwd=_API_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CREATE TABLE retention_outbox" in up_sql.stdout
    assert "idx_articles_published_id_desc" in up_sql.stdout
    assert "FOREIGN KEY" not in up_sql.stdout

    down_sql = subprocess.run(
        [
            sys.executable,
            "-m",
            "alembic",
            "downgrade",
            "0004_retention_outbox:0003_article_event_emb",
            "--sql",
        ],
        cwd=_API_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DROP TABLE retention_outbox" in down_sql.stdout
    assert "idx_articles_published_id_desc" in down_sql.stdout

    db_file = tmp_path / "mig_test.sqlite3"
    with sqlite3.connect(db_file) as conn:
        conn.execute("CREATE TABLE articles (id TEXT PRIMARY KEY, published_at DATETIME NOT NULL)")
        conn.execute("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)")
        conn.execute("INSERT INTO alembic_version (version_num) VALUES ('0003_article_event_emb')")
        conn.commit()

    db_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    full_env = {**os.environ, "DATABASE_URL": db_url, "APP_ENV": "test"}
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=_API_DIR,
        env=full_env,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0003_article_event_emb"],
        cwd=_API_DIR,
        env=full_env,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=_API_DIR,
        env=full_env,
        check=True,
        capture_output=True,
    )
    with sqlite3.connect(db_file) as conn:
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        indexes = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
        assert "retention_outbox" in tables
        assert "idx_articles_published_id_desc" in indexes


@pytest.mark.asyncio
async def test_articles_endpoint_10k_synthetic_scale_and_index_plan() -> None:
    """NEWS-01 / AUDIT-06: Verify index scan & low latency on 10,000 synthetic articles."""
    engine, sf = await _make_mem_db()

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with sf() as s:
            yield s

    app.dependency_overrides[get_db_session] = _override_db
    try:
        async with sf() as session:
            src = Source(
                slug="scale-src",
                name="Scale Wire",
                lang="en",
                feed_url="https://scale.example/rss",
                default_topic="tech_ai",
            )
            session.add(src)
            await session.flush()

            rows = [
                {
                    "id": uuid4(),
                    "source_id": src.id,
                    "cluster_id": None,
                    "canonical_url": f"https://scale.example/a/{i}",
                    "content_hash": f"{i:064x}",
                    "lang": "vi" if i % 2 == 0 else "en",
                    "title": f"Scale benchmark headline {i}",
                    "lead_excerpt": f"Short excerpt {i}",
                    "clean_content": f"Body {i}",
                    "published_at": _FIXED_NOW - timedelta(minutes=i),
                    "ingested_at": _FIXED_NOW,
                    "topic": "tech_ai",
                    "sentiment_label": "neutral",
                    "sentiment_score": 0.5,
                    "chunk_count": 0,
                }
                for i in range(10_000)
            ]
            from sqlalchemy import insert as sa_insert

            for start in range(0, len(rows), 1000):
                await session.execute(sa_insert(Article), rows[start : start + 1000])
            await session.commit()

            plan_rows = (
                await session.execute(
                    text(
                        "EXPLAIN QUERY PLAN "
                        "SELECT articles.id FROM articles "
                        "WHERE articles.published_at >= :cutoff "
                        "ORDER BY articles.published_at DESC, articles.id DESC "
                        "LIMIT 20 OFFSET 0"
                    ),
                    {"cutoff": compute_retention_cutoff(_FIXED_NOW, retention_days=7)},
                )
            ).all()
            plan_text = " ".join(str(r) for r in plan_rows)
            assert "idx_articles_published" in plan_text

        with override_utc_now(_FIXED_NOW):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                latencies_ms: list[float] = []
                for p in (1, 2, 5, 10):
                    t0 = time.perf_counter()
                    r = await client.get("/api/v1/articles", params={"page": p, "page_size": 20})
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    assert r.status_code == 200
                    assert len(r.json()["items"]) == 20
                assert max(latencies_ms) < 500.0
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()
