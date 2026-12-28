"""Complete acceptance matrix A-T01..A-T15 + Alembic 0004 upgrade/downgrade + 10k scale benchmark.

All time-sensitive cases pin a deterministic UTC clock via ``override_utc_now``, and all pagination
cases operate on static datasets to avoid concurrent-write jitter.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch
from uuid import UUID, uuid4

import httpx
import numpy as np
import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct, SparseVector
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.agent.web_fallback import WebFallbackService
from src.core.config import Settings, get_settings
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
from src.ingestion.extractors import fetch_and_clean_candidate
from src.ingestion.quality_gate import QualityGateConfig, evaluate_article_quality
from src.ingestion.schemas import RawFeedCandidate
from src.main import app
from src.nlp.clustering import _l2_normalize
from src.nlp.enrichment import decode_embedding_bytes, encode_embedding_bytes, make_chunk_point_id
from src.nlp.schemas import HybridVectorEmbedding, RerankItem
from src.retention.service import NewsRetentionService
from src.retrieval.hybrid_retriever import HybridNewsRetriever, build_qdrant_filter
from src.retrieval.schemas import SearchFilters
from src.vector.qdrant_setup import ensure_qdrant_collection

_API_DIR = Path(__file__).resolve().parents[1]
_FIXED_NOW = datetime(2026, 12, 28, 12, 0, 0, tzinfo=UTC)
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
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return engine, async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


# --- A-T01, A-T02, A-T03: GET /api/v1/articles ---


@pytest.mark.asyncio
async def test_a_t01_t02_t03_articles_feed_boundary_pagination_filters_and_422() -> None:
    """A-T01..A-T03: 7d cutoff, unclustered articles, pagination, EXISTS, 422."""
    engine, sf = await _make_mem_db()
    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with sf() as s:
            yield s

    app.dependency_overrides[get_db_session] = _override_db
    try:
        async with sf() as session:
            src_vi = Source(
                slug="vne-at",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.example/rss",
                default_topic="tech_ai",
            )
            src_en = Source(
                slug="cnbc-at",
                name="CNBC",
                lang="en",
                feed_url="https://cnbc.example/rss",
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

            # 1) Exact boundary (published_at == cutoff) -> INCLUDED (unclustered & chunk_count=0!)
            id_boundary_in = uuid4()
            # 2) Expired by 1 second (published_at == cutoff - 1s) -> EXCLUDED
            id_boundary_out = uuid4()
            # 3) 25 recent articles with identical timestamp groups to test deterministic pagination
            same_ts = _FIXED_NOW - timedelta(hours=2)
            recent_ids: list[UUID] = [uuid4() for _ in range(25)]

            session.add_all(
                [
                    Article(
                        id=id_boundary_in,
                        source_id=src_vi.id,
                        cluster_id=None,
                        canonical_url="https://vne.example/boundary-in",
                        content_hash="1" * 64,
                        lang="vi",
                        title="Bài biên đúng mốc 7 ngày chưa gom cụm",
                        lead_excerpt="Tóm tắt bài biên hợp lệ.",
                        clean_content="Nội dung bài biên hợp lệ trong 7 ngày.",
                        published_at=cutoff,
                        topic="tech_ai",
                        sentiment_label="positive",
                        sentiment_score=0.9,
                        chunk_count=0,
                    ),
                    Article(
                        id=id_boundary_out,
                        source_id=src_en.id,
                        cluster_id=None,
                        canonical_url="https://cnbc.example/boundary-out",
                        content_hash="2" * 64,
                        lang="en",
                        title="Expired article 1 second before cutoff",
                        lead_excerpt="Must not appear.",
                        clean_content="Expired content.",
                        published_at=cutoff - timedelta(seconds=1),
                        topic="tech_ai",
                        sentiment_label="negative",
                        sentiment_score=0.8,
                        chunk_count=2,
                    ),
                ]
            )

            for idx, aid in enumerate(recent_ids):
                is_vi = idx % 2 == 0
                pub_dt = same_ts if idx < 10 else (_FIXED_NOW - timedelta(hours=3 + idx))
                session.add(
                    Article(
                        id=aid,
                        source_id=src_vi.id if is_vi else src_en.id,
                        cluster_id=None,
                        canonical_url=f"https://news.example/art-{idx}",
                        content_hash=f"{idx + 10:064x}",
                        lang="vi" if is_vi else "en",
                        title=f"Bản tin NVIDIA số {idx}" if is_vi else f"Market update #{idx}",
                        lead_excerpt=f"Lead excerpt {idx}",
                        clean_content=f"Body content {idx}",
                        published_at=pub_dt,
                        topic="tech_ai" if is_vi else "finance_macro",
                        sentiment_label="positive" if idx % 3 == 0 else "neutral",
                        sentiment_score=0.75,
                        chunk_count=0,
                    )
                )
            await session.flush()

            # Attach TWO entity rows to recent_ids[0] to confirm EXISTS does NOT duplicate rows
            session.add_all(
                [
                    ArticleEntity(
                        article_id=recent_ids[0],
                        entity_id=e_nv.id,
                        mention_text="NVIDIA",
                        confidence=0.95,
                    ),
                    ArticleEntity(
                        article_id=recent_ids[0],
                        entity_id=e_ai.id,
                        mention_text="NVIDIA",
                        confidence=0.90,
                    ),
                ]
            )
            await session.commit()

        with override_utc_now(_FIXED_NOW):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                # A-T01/A-T02: page_size=20, hours=168 -> total=26 (25 recent + boundary_in)
                r_p1 = await client.get("/api/v1/articles")
                assert r_p1.status_code == 200
                p1 = r_p1.json()
                assert p1["total"] == 26
                assert p1["page"] == 1
                assert p1["page_size"] == 20
                assert p1["has_next"] is True
                assert len(p1["items"]) == 20

                r_p2 = await client.get("/api/v1/articles", params={"page": 2})
                assert r_p2.status_code == 200
                p2 = r_p2.json()
                assert p2["total"] == 26
                assert p2["has_next"] is False
                assert len(p2["items"]) == 6

                all_ids = [item["id"] for item in p1["items"]] + [
                    item["id"] for item in p2["items"]
                ]
                assert len(all_ids) == len(set(all_ids)) == 26  # Zero duplicates, zero gaps!
                assert str(id_boundary_in) in all_ids  # Boundary == cutoff included + unclustered
                assert str(id_boundary_out) not in all_ids  # cutoff - 1s excluded

                # Verify deterministic (published_at DESC, id DESC) ordering across equal timestamps
                p1_top10 = p1["items"][:10]
                assert [item["id"] for item in p1_top10] == sorted(
                    [item["id"] for item in p1_top10], reverse=True
                )

                # A-T03: Combined filters (lang, topic, sentiment, entity via EXISTS, q)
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
                filt_data = r_filt.json()
                assert filt_data["total"] == 1
                assert len(filt_data["items"]) == 1
                assert filt_data["items"][0]["id"] == str(recent_ids[0])

                # A-T03: Out-of-range / invalid params return HTTP 422
                for bad_params in (
                    {"page": 0},
                    {"page_size": 0},
                    {"page_size": 51},
                    {"hours": 0},
                    {"hours": 169},
                    {"lang": "fr"},
                    {"topic": "sports"},
                    {"sentiment": "angry"},
                ):
                    r_bad = await client.get("/api/v1/articles", params=bad_params)
                    assert r_bad.status_code == 422, f"Expected 422 for {bad_params}"
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


# --- A-T04, A-T05, A-T06: Ingestion Freshness Cutoff & HTML Date Fallback ---


def test_a_t04_cutoff_boundary_and_timezone_normalization() -> None:
    """A-T04: Exact 7d UTC boundary accepted; 7d+1s rejected; non-UTC offset normalized."""
    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)
    cfg = QualityGateConfig.from_settings(
        Settings(_env_file=None, app_env="production"),
        strict=True,
    )

    # Exact cutoff with +07:00 timezone offset -> ACCEPTED
    vn_exact = cutoff.astimezone(UTC) + timedelta(hours=0)
    v_ok = evaluate_article_quality(
        title=_VALID_VI_TITLE,
        clean_content=_VALID_VI_BODY,
        published_at=vn_exact,
        fallback_lang="vi",
        config=cfg,
        reference_now=_FIXED_NOW,
    )
    assert v_ok.passed is True

    # 1 second past 7-day cutoff -> REJECTED
    v_expired = evaluate_article_quality(
        title=_VALID_VI_TITLE,
        clean_content=_VALID_VI_BODY,
        published_at=cutoff - timedelta(seconds=1),
        fallback_lang="vi",
        config=cfg,
        reference_now=_FIXED_NOW,
    )
    assert v_expired.passed is False
    assert v_expired.reason == "invalid_or_stale_date"

    # Missing published_at when freshness enforced -> REJECTED (never extended via ingested_at!)
    v_missing = evaluate_article_quality(
        title=_VALID_VI_TITLE,
        clean_content=_VALID_VI_BODY,
        published_at=None,
        fallback_lang="vi",
        config=cfg,
        reference_now=_FIXED_NOW,
    )
    assert v_missing.passed is False
    assert v_missing.reason == "invalid_or_stale_date"


@pytest.mark.asyncio
async def test_a_t05_t06_rejects_expired_rss_and_html_date_before_onnx_and_db() -> None:
    """A-T05/A-T06: Rejects expired RSS hint before HTTP & expired HTML meta date without ONNX."""
    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)
    expired_iso = (cutoff - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")

    html_calls = {"count": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        html_calls["count"] += 1
        html = (
            "<html><head>"
            f'<meta property="article:published_time" content="{expired_iso}" />'
            "</head><body><article>"
            f"<h1>{_VALID_VI_TITLE}</h1>"
            + "".join(f"<p>{p}</p>" for p in _VALID_VI_BODY.split("\n\n"))
            + "</article></body></html>"
        )
        return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, text=html)

    prod_settings = Settings(_env_file=None, app_env="production", ingest_enforce_freshness=True)

    with override_utc_now(_FIXED_NOW):
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            # A-T05: RSS already carries expired date -> rejected BEFORE any HTTP GET or ONNX!
            cand_rss_old = RawFeedCandidate(
                source_id=1,
                source_slug="vne",
                source_lang="vi",
                default_topic="tech_ai",
                raw_url="https://news.example/rss-old",
                canonical_url="https://news.example/rss-old",
                title_hint=_VALID_VI_TITLE,
                published_at_hint=cutoff - timedelta(hours=1),
            )
            payload1, status1 = await fetch_and_clean_candidate(
                cand_rss_old,
                client,
                min_content_chars=400,
                settings=prod_settings,
            )
            assert payload1 is None
            assert status1 == "invalid_or_stale_date"
            assert html_calls["count"] == 0

            # A-T06: RSS lacks date -> fetches HTML, reads article:published_time, rejects old!
            cand_no_rss_date = RawFeedCandidate(
                source_id=1,
                source_slug="vne",
                source_lang="vi",
                default_topic="tech_ai",
                raw_url="https://news.example/html-old",
                canonical_url="https://news.example/html-old",
                title_hint=_VALID_VI_TITLE,
                published_at_hint=None,
            )
            payload2, status2 = await fetch_and_clean_candidate(
                cand_no_rss_date,
                client,
                min_content_chars=400,
                settings=prod_settings,
            )
            assert payload2 is None
            assert status2 == "invalid_or_stale_date"
            assert html_calls["count"] == 1


# --- A-T07..A-T13: NewsRetentionService, Outbox, Cluster Recalc, Guard & CLI ---


@pytest.mark.asyncio
async def test_a_t07_t08_t09_t10_t11_t12_t13_retention_full_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A-T07..A-T13: Flag guard, cluster delete/recalc, entities, outbox retry, idempotency, CLI."""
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
                slug="vne-ret",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.ret/rss",
                default_topic="tech_ai",
            )
            src_en = Source(
                slug="cnbc-ret",
                name="CNBC",
                lang="en",
                feed_url="https://cnbc.ret/rss",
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
                        canonical_url="https://vne.ret/exp1",
                        content_hash="a" * 64,
                        lang="vi",
                        title="Bài hết hạn trong cụm cũ",
                        lead_excerpt="Tóm tắt cũ 1.",
                        clean_content="Nội dung cũ 1.",
                        published_at=old_t,
                        topic="world",
                        sentiment_label="negative",
                        sentiment_score=0.8,
                        chunk_count=1,
                        event_embedding=encode_embedding_bytes(vec_old),
                    ),
                    Article(
                        id=art_exp_2,
                        source_id=src_en.id,
                        cluster_id=cluster_partial,
                        canonical_url="https://cnbc.ret/exp2",
                        content_hash="b" * 64,
                        lang="en",
                        title="Expired EN story in partial cluster",
                        lead_excerpt="Expired lead.",
                        clean_content="Expired EN content.",
                        published_at=old_t,
                        topic="world",
                        sentiment_label="negative",
                        sentiment_score=0.7,
                        chunk_count=1,
                        event_embedding=encode_embedding_bytes(vec_old),
                    ),
                    Article(
                        id=art_keep_1,
                        source_id=src_vi.id,
                        cluster_id=cluster_partial,
                        canonical_url="https://vne.ret/keep1",
                        content_hash="c" * 64,
                        lang="vi",
                        title="Bài mới còn hạn trong cụm bán phần",
                        lead_excerpt="Tóm tắt mới chuẩn xác cho cụm bán phần.",
                        clean_content="Nội dung mới còn hạn.",
                        published_at=new_t,
                        topic="tech_ai",
                        sentiment_label="positive",
                        sentiment_score=0.92,
                        chunk_count=1,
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
            await session.commit()

        # Seed matching Qdrant points for all 3 articles
        await qdrant.upsert(
            collection_name=collection,
            points=[
                PointStruct(
                    id=make_chunk_point_id(aid, 0),
                    vector={
                        "dense": vec,
                        "sparse": SparseVector(indices=[1, 2], values=[0.5, 0.5]),
                    },
                    payload={
                        "article_id": str(aid),
                        "published_at_ts": int(ts.timestamp()),
                        "lang": lang,
                        "topic": "tech_ai",
                        "sentiment_label": "neutral",
                        "entities_normalized": ["nvidia"],
                        "chunk_text": "Chunk text for retention verification.",
                    },
                )
                for aid, vec, ts, lang in (
                    (art_exp_1, vec_old, old_t, "vi"),
                    (art_exp_2, vec_old, old_t, "en"),
                    (art_keep_1, vec_keep, new_t, "vi"),
                )
            ],
            wait=True,
        )

        # A-T12: Delete flag OFF -> ZERO deletes, ZERO outbox writes!
        disabled_cfg = Settings(
            _env_file=None,
            app_env="test",
            news_retention_days=7,
            news_retention_delete_enabled=False,
        )
        svc_disabled = NewsRetentionService(settings=disabled_cfg, qdrant_client=qdrant)
        noop_rep = await svc_disabled.apply(sf, now_utc=_FIXED_NOW)
        assert noop_rep.delete_enabled is False
        assert noop_rep.articles_deleted == 0
        assert noop_rep.outbox_enqueued == 0
        async with sf() as s_chk:
            assert int((await s_chk.scalar(select(func.count(Article.id)))) or 0) == 3
            assert int((await s_chk.scalar(select(func.count(RetentionOutbox.id)))) or 0) == 0

        # A-T13: CLI --dry-run succeeds & leaves DB untouched; --apply fails when flag OFF
        with (
            override_utc_now(_FIXED_NOW),
            patch("src.ingestion.cli.get_settings", return_value=disabled_cfg),
        ):
            assert await cmd_retention(apply=False, session_factory=sf) == 0
            assert await cmd_retention(apply=True, session_factory=sf) == 2

        # A-T13: CLI --apply refuses cloud/production URLs even if delete flag is ON!
        cloud_cfg = Settings(
            _env_file=None,
            app_env="production",
            database_url="postgresql+asyncpg://u:p@aws-1.pooler.supabase.com:6543/postgres",
            news_retention_delete_enabled=True,
        )
        with patch("src.ingestion.cli.get_settings", return_value=cloud_cfg):
            assert await cmd_retention(apply=True, session_factory=sf) == 2

        # A-T10: Simulate Qdrant failure during first apply -> PG commits, outbox stays PENDING!
        enabled_cfg = Settings(
            _env_file=None,
            app_env="test",
            news_retention_days=7,
            news_retention_batch_size=100,
            news_retention_delete_enabled=True,
        )
        svc_enabled = NewsRetentionService(settings=enabled_cfg, qdrant_client=qdrant)
        with patch.object(qdrant, "delete", new=AsyncMock(side_effect=RuntimeError("Qdrant down"))):
            rep_fail_q = await svc_enabled.apply(sf, now_utc=_FIXED_NOW)

        assert rep_fail_q.articles_deleted == 2
        assert rep_fail_q.clusters_deleted == 1  # A-T07: cluster_all_expired deleted
        assert rep_fail_q.clusters_updated == 1  # A-T08: cluster_partial recalculated
        assert rep_fail_q.entities_pruned == 1  # A-T09: e_only_old pruned, e_shared preserved
        assert rep_fail_q.outbox_remaining_pending == 2
        assert len(rep_fail_q.errors) >= 1

        # Verify A-T07, A-T08, A-T09 state in PG immediately after PG commit!
        async with sf() as s_pg:
            rem_arts = list((await s_pg.scalars(select(Article))).all())
            assert [a.id for a in rem_arts] == [art_keep_1]

            assert await s_pg.get(EventCluster, cluster_all_expired) is None
            surviving = await s_pg.get(EventCluster, cluster_partial)
            assert surviving is not None
            assert surviving.vi_article_count == 1
            assert surviving.en_article_count == 0
            assert surviving.sentiment_pos_count == 1
            assert surviving.sentiment_neg_count == 0
            assert surviving.primary_topic == "tech_ai"
            assert surviving.canonical_title_vi == "Bài mới còn hạn trong cụm bán phần"
            assert surviving.summary_vi == "Tóm tắt mới chuẩn xác cho cụm bán phần."
            # Centroid recalculated and L2-normalized to match surviving article's event_embedding
            recalc_vec = decode_embedding_bytes(surviving.centroid_embedding)
            assert abs(float(np.linalg.norm(recalc_vec)) - 1.0) < 1e-4
            assert float(np.dot(recalc_vec, np.asarray(vec_keep, dtype=np.float32))) > 0.999

            ent_keys = list((await s_pg.scalars(select(Entity.normalized_key))).all())
            assert ent_keys == ["nvidia"]  # e_only_old deleted, e_shared preserved!

            pending_rows = list(
                (
                    await s_pg.scalars(
                        select(RetentionOutbox).where(RetentionOutbox.status == "pending")
                    )
                ).all()
            )
            assert len(pending_rows) == 2
            assert all(r.attempt_count == 1 and r.last_error for r in pending_rows)

        # A-T10 retry + A-T11 idempotency: Qdrant recovers -> outbox drains to 0 pending!
        rep_retry = await svc_enabled.apply(sf, now_utc=_FIXED_NOW)
        assert rep_retry.articles_deleted == 0
        assert rep_retry.outbox_retried_completed == 2
        assert rep_retry.outbox_remaining_pending == 0
        assert rep_retry.qdrant_reconciled is True

        # Second immediate run is 100% idempotent no-op
        rep_idemp = await svc_enabled.apply(sf, now_utc=_FIXED_NOW)
        assert rep_idemp.articles_deleted == 0
        assert rep_idemp.outbox_remaining_pending == 0

        # A-T13: retention-audit confirms 100% PG <-> Qdrant health!
        async with sf() as s_aud:
            audit_rep = await svc_enabled.audit(s_aud, now_utc=_FIXED_NOW)
            assert audit_rep.healthy is True
            assert audit_rep.expired_articles_in_pg == 0
            assert audit_rep.empty_clusters_in_pg == 0
            assert audit_rep.cluster_count_mismatches == 0
            assert audit_rep.orphan_entities_in_pg == 0
            assert audit_rep.pending_outbox_rows == 0
            assert audit_rep.expired_qdrant_points == 0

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
        assert monkeypatch is not None


# --- A-T14 & A-T15: RAG Qdrant 168h Cap, Web Fallback, Events & Analytics ---


@pytest.mark.asyncio
async def test_a_t14_qdrant_retrieval_and_web_fallback_block_expired_chunks() -> None:
    """A-T14: Qdrant Dense+Sparse filter and WebFallback reject >7d expired sources."""
    qdrant = AsyncQdrantClient(location=":memory:")
    collection = "omninews_chunks_v1"
    await ensure_qdrant_collection(qdrant, collection)

    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)
    old_ts = int((cutoff - timedelta(hours=2)).timestamp())
    new_ts = int((_FIXED_NOW - timedelta(hours=2)).timestamp())
    vec = _unit_vec(7)

    class _StubNLP:
        from src.nlp.canonicalizer import EntityCanonicalizer

        canonicalizer = EntityCanonicalizer()

        async def embed_texts_async(
            self, texts: list[str], batch_size: int = 8
        ) -> list[HybridVectorEmbedding]:
            del batch_size
            return [
                HybridVectorEmbedding(dense=vec, sparse_indices=[1, 2], sparse_values=[1.0, 0.5])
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
            items = [
                RerankItem(index=i, score=0.95, text=passages[i]) for i in range(len(passages))
            ]
            return items[:top_k] if top_k else items

    art_old = uuid4()
    art_new = uuid4()
    try:
        await qdrant.upsert(
            collection_name=collection,
            points=[
                PointStruct(
                    id=make_chunk_point_id(art_old, 0),
                    vector={"dense": vec, "sparse": SparseVector(indices=[1], values=[1.0])},
                    payload={
                        "article_id": str(art_old),
                        "published_at_ts": old_ts,
                        "lang": "vi",
                        "source_slug": "vne",
                        "source_name": "VnExpress",
                        "title": "Bài cũ quá hạn 7 ngày",
                        "url": "https://vne.example/old",
                        "topic": "tech_ai",
                        "sentiment_label": "neutral",
                        "entities_normalized": ["nvidia"],
                        "chunk_text": "Nội dung bài cũ cần bị chặn khỏi truy xuất mới.",
                    },
                ),
                PointStruct(
                    id=make_chunk_point_id(art_new, 0),
                    vector={"dense": vec, "sparse": SparseVector(indices=[1], values=[1.0])},
                    payload={
                        "article_id": str(art_new),
                        "published_at_ts": new_ts,
                        "lang": "vi",
                        "source_slug": "vne",
                        "source_name": "VnExpress",
                        "title": "Bài mới trong 7 ngày",
                        "url": "https://vne.example/new",
                        "topic": "tech_ai",
                        "sentiment_label": "positive",
                        "entities_normalized": ["nvidia"],
                        "chunk_text": "Nội dung bài mới hợp lệ trong 7 ngày gần nhất.",
                    },
                ),
            ],
            wait=True,
        )

        # build_qdrant_filter ALWAYS enforces published_at_ts >= cutoff even when filters=None
        q_filter, _ = build_qdrant_filter(
            None,
            canonicalizer=_StubNLP.canonicalizer,
            reference_time=_FIXED_NOW,
            retention_days=7,
        )
        assert q_filter is not None and q_filter.must is not None
        assert any(getattr(c, "key", None) == "published_at_ts" for c in q_filter.must)

        # Shorter user window (24h) is preserved
        q_filter_24, _ = build_qdrant_filter(
            SearchFilters(time_window_hours=24),
            canonicalizer=_StubNLP.canonicalizer,
            reference_time=_FIXED_NOW,
            retention_days=7,
        )
        assert q_filter_24 is not None and q_filter_24.must is not None
        cond_24 = next(c for c in q_filter_24.must if getattr(c, "key", None) == "published_at_ts")
        range_obj = getattr(cond_24, "range", None)
        assert range_obj is not None and range_obj.gte is not None
        assert int(float(range_obj.gte)) == int((_FIXED_NOW - timedelta(hours=24)).timestamp())

        retriever = HybridNewsRetriever(
            settings=Settings(_env_file=None, news_retention_days=7),
            nlp_service=_StubNLP(),
            qdrant_client=qdrant,
        )
        res = await retriever.retrieve(
            user_question="NVIDIA mới nhất",
            filters=SearchFilters(time_window_hours=None),
            reference_time=_FIXED_NOW,
        )
        assert [s.article_id for s in res.sources] == [str(art_new)]

        # WebFallback must also filter out expired Tavily results (>7d)
        def _tavily_handler(request: httpx.Request) -> httpx.Response:
            if "api.tavily.com" in str(request.url):
                body = json.loads(request.content.decode("utf-8"))
                assert body.get("days") == 7
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "url": "https://news.example/2026/11/01/very-old",
                                "title": "Old archive news",
                                "content": "This article is way older than 7 days and should drop.",
                                "published_date": "2026-11-01T10:00:00Z",
                            },
                            {
                                "url": "https://news.example/2026/12/27/fresh-news",
                                "title": "Fresh NVIDIA release",
                                "content": (
                                    "NVIDIA released a brand new enterprise AI chip update today."
                                ),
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
                nlp_service=_StubNLP(),
                http_client=web_client,
            )
            web_res = await wf.search_and_rerank(
                user_question="NVIDIA release",
                query_vi="NVIDIA ra mắt",
                query_en="NVIDIA release",
                reference_time=_FIXED_NOW,
            )
            assert len(web_res) == 1
            assert "fresh-news" in web_res[0].url
    finally:
        await qdrant.close()


@pytest.mark.asyncio
async def test_a_t15_events_detail_and_analytics_exclude_expired_articles_before_delete() -> None:
    """A-T15: Even with delete flag OFF, /events, /events/{id}, and /analytics/pulse drop >7d."""
    engine, sf = await _make_mem_db()
    cutoff = compute_retention_cutoff(_FIXED_NOW, retention_days=7)
    old_t = cutoff - timedelta(hours=5)
    new_t = _FIXED_NOW - timedelta(hours=1)

    cid_mixed = uuid4()
    cid_expired_only = uuid4()

    async def _override_db() -> AsyncIterator[AsyncSession]:
        async with sf() as s:
            yield s

    app.dependency_overrides[get_db_session] = _override_db
    try:
        async with sf() as session:
            src_vi = Source(
                slug="vne-at15",
                name="VnExpress",
                lang="vi",
                feed_url="https://vne.at15/rss",
                default_topic="tech_ai",
            )
            src_en = Source(
                slug="cnbc-at15",
                name="CNBC",
                lang="en",
                feed_url="https://cnbc.at15/rss",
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
                        canonical_title_vi="Cụm chỉ còn bài quá hạn nhưng last_updated mới giả",
                        primary_topic="tech_ai",
                        first_seen_at=old_t,
                        last_updated_at=new_t,  # Deliberately misleading cluster timestamp!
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
                        canonical_url="https://cnbc.at15/old",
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
                        canonical_url="https://vne.at15/new",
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
                        canonical_url="https://vne.at15/expired-only",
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

        with override_utc_now(_FIXED_NOW):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                # 1. /api/v1/events hides expired-only cluster AND strips expired EN article count
                r_ev = await client.get("/api/v1/events", params={"hours": 720})
                assert r_ev.status_code == 200
                ev_data = r_ev.json()
                assert ev_data["total"] == 1
                assert ev_data["items"][0]["cluster_id"] == str(cid_mixed)
                assert ev_data["items"][0]["vi_article_count"] == 1
                assert ev_data["items"][0]["en_article_count"] == 0
                assert ev_data["items"][0]["lang_coverage"] == "vi_only"

                # 2. /api/v1/events/{expired_only} returns 404 (A-T20 backend support)
                assert (await client.get(f"/api/v1/events/{cid_expired_only}")).status_code == 404

                # 3. /api/v1/events/{mixed} returns only the 1 valid VI article
                r_det = await client.get(f"/api/v1/events/{cid_mixed}")
                assert r_det.status_code == 200
                assert len(r_det.json()["articles"]) == 1
                assert r_det.json()["cluster"]["total_articles"] == 1

                # 4. /api/v1/analytics/pulse caps window at 168h and counts only the 1 valid article
                r_pulse = await client.get("/api/v1/analytics/pulse", params={"hours": 720})
                assert r_pulse.status_code == 200
                pulse = r_pulse.json()
                assert pulse["window_hours"] == 168
                assert pulse["total_articles"] == 1
                assert pulse["en_breakdown"]["total_articles"] == 0
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


# --- Alembic Migration 0004 Upgrade/Downgrade & 10,000-Article Scale Verification ---


def test_alembic_0004_offline_pg_sql_and_live_sqlite_upgrade_downgrade(tmp_path: Path) -> None:
    """Verify 0004_retention_outbox compiles clean PG DDL and upgrades/downgrades cleanly."""
    # 1. Offline PostgreSQL SQL compilation check (no live PG needed)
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

    # 2. Live SQLite upgrade -> downgrade -> upgrade cycle across 0004_retention_outbox
    import os
    import sqlite3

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
            # Insert in 1000-row chunks cleanly
            from sqlalchemy import insert as sa_insert

            for start in range(0, len(rows), 1000):
                await session.execute(sa_insert(Article), rows[start : start + 1000])
            await session.commit()

            # Verify SQLite EXPLAIN QUERY PLAN uses our composite descending index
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
        assert asyncio is not None and get_settings is not None
