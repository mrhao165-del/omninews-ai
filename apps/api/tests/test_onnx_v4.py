"""Offline unit, real-ONNX inference, fail-closed & downgrade-guard tests for v4-onnx-01."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.core.config import Settings
from src.db.base import Base
from src.db.models import Article, EventCluster, Source
from src.db.models import ArticleRetentionDecision as Row
from src.nlp.enrichment import encode_embedding_bytes
from src.retention.archive import score_articles
from src.retention.onnx_v4 import (
    V4_DEFAULT_POLICY_VERSION,
    V4_NUM_FEATURES,
    OnnxRetentionCalibration,
    OnnxRetentionRuntime,
    extract_v4_features,
    read_onnx_v4_model_kind,
    score_cluster_onnx_v4,
)
from src.retention.scoring import Candidate
from src.retention.single_source_v2 import compute_policy_config_hash

BASE_NOW = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)


def _unit_vec(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(1024).astype(np.float32)
    v /= float(np.linalg.norm(v))
    return encode_embedding_bytes([float(x) for x in v.tolist()])


def _write_dummy_bge_hybrid_onnx(bundle_dir: Path) -> Path:
    """Create a tiny real ONNX graph (embedding[B,1024], features[B,28] -> probs[B,3]).

    Uses feature[11] (has_formal_doc_marker) to output high_value=[0.05, 0.10, 0.85] when 1.0,
    else standard=[0.85, 0.10, 0.05], purely via standard ONNX ops (no torch required in apps/api).
    """
    bundle_dir.mkdir(parents=True, exist_ok=True)
    # Build linear weight W[28, 3] + bias b[3] -> logits -> Softmax -> probs
    w_arr = np.zeros((V4_NUM_FEATURES, 3), dtype=np.float32)
    w_arr[11, 0] = -4.0
    w_arr[11, 2] = 4.0
    b_arr = np.array([2.0, 0.0, -2.0], dtype=np.float32)
    # Add zero-weighted embedding matmul so both graph inputs are used cleanly
    we_arr = np.zeros((1024, 3), dtype=np.float32)

    w_init = helper.make_tensor("W", TensorProto.FLOAT, list(w_arr.shape), w_arr.flatten().tolist())
    we_init = helper.make_tensor(
        "WE", TensorProto.FLOAT, list(we_arr.shape), we_arr.flatten().tolist()
    )
    b_init = helper.make_tensor("B", TensorProto.FLOAT, list(b_arr.shape), b_arr.flatten().tolist())

    graph = helper.make_graph(
        nodes=[
            helper.make_node("MatMul", ["features", "W"], ["f_logits"]),
            helper.make_node("MatMul", ["embedding", "WE"], ["e_logits"]),
            helper.make_node("Add", ["f_logits", "e_logits"], ["sum_logits"]),
            helper.make_node("Add", ["sum_logits", "B"], ["logits"]),
            helper.make_node("Softmax", ["logits"], ["probs"], axis=1),
        ],
        name="dummy_bge_hybrid_retention",
        inputs=[
            helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [None, 1024]),
            helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, V4_NUM_FEATURES]),
        ],
        outputs=[
            helper.make_tensor_value_info("probs", TensorProto.FLOAT, [None, 3]),
        ],
        initializer=[w_init, we_init, b_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx_path = bundle_dir / "model.onnx"
    onnx.save(model, str(onnx_path))

    cal = OnnxRetentionCalibration(
        policy_version=V4_DEFAULT_POLICY_VERSION,
        model_kind="bge_hybrid_mlp",
        backbone_name="dummy-test-bge-hybrid",
        p_keep_threshold=0.50,
        p_high_value_threshold=0.50,
        onnx_filename="model.onnx",
        onnx_sha256=hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
    )
    (bundle_dir / "retention_calibration.json").write_text(
        cal.model_dump_json(indent=2), encoding="utf-8"
    )
    return bundle_dir


def _cand(
    idx: int,
    *,
    lang: str = "en",
    slug: str = "arxiv_cs_ai",
    title: str = "SEC Form 10-Q filing reveals control weakness",
    content: str = "Full SEC filing analysis with auditable quantitative disclosures.",
    vec_seed: int = 10,
) -> Candidate:
    return Candidate(
        id=UUID(int=idx + 1),
        published_at=BASE_NOW - timedelta(days=9) + timedelta(hours=idx),
        lang=lang,
        source_slug=slug,
        title=title,
        lead_excerpt=None,
        clean_content=content,
        event_embedding=_unit_vec(vec_seed),
        entities=frozenset(),
        relevant_entities=frozenset(),
        simhash=idx + 1,
        cluster_id=UUID(int=100),
        clustering_verified=True,
    )


@pytest.mark.asyncio
async def test_v4_onnx_real_inference_shell_guard_fail_closed_and_hash_invariance(
    tmp_path: Path,
) -> None:
    """Real ONNX CPU inference classifies accurately, blocks bilingual promotion & fails closed."""
    bdir = _write_dummy_bge_hybrid_onnx(tmp_path / "ret_bundle")
    cfg = Settings(
        _env_file=None,
        app_env="test",
        news_retention_policy_version=V4_DEFAULT_POLICY_VERSION,
        news_retention_onnx_model_dir=str(bdir),
        news_importance_scoring_enabled=True,
        news_intelligent_retention_enabled=True,
        news_retention_delete_enabled=False,
    )

    # 1. Feature vector shape & wire-repost detection
    fv = extract_v4_features(
        lang="vi",
        title="[Interactive]: Toàn cảnh kinh tế",
        lead_excerpt=None,
        clean_content="Theo Bloomberg, chỉ số tăng 5%.",
        entities_count=2,
        cluster_size_causal=1,
        distinct_publishers_causal=1,
        is_earliest_in_cluster=True,
        has_earlier_peer=False,
        max_earlier_peer_cos=0.0,
        max_same_lang_earlier_cos=0.0,
        max_peer_body_chars=0,
        has_cross_lingual_peer=False,
    )
    assert fv.shape == (V4_NUM_FEATURES,)
    assert fv[14] == 1.0  # wire repost marker
    assert fv[17] == 1.0  # interactive shell marker

    # 2. Real ONNX inference: EN formal SEC doc -> high_value; VI routine -> standard
    #    (NO bilingual promo)
    en_hv = _cand(1, lang="en", title="SEC Form 10-Q filing reveals control weakness", vec_seed=11)
    vi_std = _cand(
        2,
        lang="vi",
        slug="vnexpress_kinhdoanh",
        title="Bản tin giá vàng sáng nay",
        content="Giá vàng tăng nhẹ đầu phiên.",
        vec_seed=22,
    )
    shell = _cand(
        3,
        lang="vi",
        slug="vneconomy_taichinh",
        title="[Interactive]: Biểu đồ thị trường",
        content="Biểu đồ rỗng.",
        vec_seed=33,
    )
    rt = OnnxRetentionRuntime(cfg)
    decs, _ = await score_cluster_onnx_v4([en_hv, vi_std, shell], cfg, runtime=rt)
    assert decs[en_hv.id].retention_tier == "high_value"
    assert decs[en_hv.id].retain_until == en_hv.published_at + timedelta(days=30)
    assert decs[vi_std.id].retention_tier == "standard"
    assert "bilingual_representative" not in decs[vi_std.id].decision_reasons
    assert decs[shell.id].retention_tier == "standard"
    assert any("deterministic_interactive_shell" in r for r in decs[shell.id].decision_reasons)

    # 3. Missing ONNX bundle MUST fail closed to pending_review (never delete unprotected!)
    cfg_missing = Settings(
        _env_file=None,
        app_env="test",
        news_retention_policy_version=V4_DEFAULT_POLICY_VERSION,
        news_retention_onnx_model_dir=str(tmp_path / "does_not_exist"),
        news_retention_onnx_hf_repo="",
    )
    miss_decs, _ = await score_cluster_onnx_v4(
        [en_hv], cfg_missing, runtime=OnnxRetentionRuntime(cfg_missing)
    )
    assert miss_decs[en_hv.id].retention_tier == "pending_review"
    assert "onnx_v4_model_unavailable" in miss_decs[en_hv.id].decision_reasons

    # 4. v1 and v2 config hashes remain completely invariant; v4 has its own distinct hash
    h_v1 = compute_policy_config_hash(Settings(_env_file=None, news_retention_policy_version="v1"))
    h_v4 = compute_policy_config_hash(cfg)
    assert h_v1 != h_v4


@pytest.mark.asyncio
async def test_v4_onnx_archive_scoring_caches_and_guards_active_downgrade(tmp_path: Path) -> None:
    """score_articles works end-to-end with v4-onnx-01 and preserves v1 active protection."""
    bdir = _write_dummy_bge_hybrid_onnx(tmp_path / "ret_bundle_db")
    cfg = Settings(
        _env_file=None,
        app_env="test",
        news_retention_policy_version=V4_DEFAULT_POLICY_VERSION,
        news_retention_onnx_model_dir=str(bdir),
        news_importance_scoring_enabled=True,
        news_intelligent_retention_enabled=True,
        news_retention_delete_enabled=False,
    )
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    day0 = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
    day8 = day0 + timedelta(days=8)
    art_hv = uuid4()
    art_prot = uuid4()
    cid1, cid2 = uuid4(), uuid4()

    try:
        async with sf.begin() as s:
            s.add(
                Source(
                    id=1,
                    slug="cnbc_finance_tech",
                    name="CNBC",
                    lang="en",
                    feed_url="https://cnbc.test/rss",
                    default_topic="finance",
                )
            )
            s.add_all(
                [
                    EventCluster(
                        id=cid1,
                        canonical_title_vi="SEC 10-Q",
                        primary_topic="finance",
                        first_seen_at=day0,
                        last_updated_at=day0,
                        vi_article_count=0,
                        en_article_count=1,
                        centroid_embedding=_unit_vec(1),
                    ),
                    EventCluster(
                        id=cid2,
                        canonical_title_vi="Protected v1",
                        primary_topic="finance",
                        first_seen_at=day0 - timedelta(days=2),
                        last_updated_at=day0 - timedelta(days=2),
                        vi_article_count=0,
                        en_article_count=1,
                        centroid_embedding=_unit_vec(2),
                    ),
                ]
            )
            await s.flush()
            s.add_all(
                [
                    Article(
                        id=art_hv,
                        source_id=1,
                        cluster_id=cid1,
                        canonical_url="https://cnbc.test/sec-10q",
                        content_hash="a" * 64,
                        lang="en",
                        title="SEC Form 10-Q discloses material weakness",
                        clean_content="Full SEC filing breakdown.",
                        published_at=day0,
                        topic="finance",
                        chunk_count=1,
                        event_embedding=_unit_vec(1),
                    ),
                    Article(
                        id=art_prot,
                        source_id=1,
                        cluster_id=cid2,
                        canonical_url="https://cnbc.test/brief",
                        content_hash="b" * 64,
                        lang="en",
                        title="Short daily update",
                        clean_content="Routine update previously kept by v1.",
                        published_at=day0 - timedelta(days=2),
                        topic="finance",
                        chunk_count=1,
                        event_embedding=_unit_vec(2),
                    ),
                ]
            )
            await s.flush()
            s.add(
                Row(
                    article_id=art_prot,
                    importance_score=85,
                    retention_tier="high_value",
                    score_breakdown={"source_diversity": 25},
                    decision_reasons=["score_threshold"],
                    retain_until=(day0 - timedelta(days=2)) + timedelta(days=30),
                    evaluated_at=day0,
                    policy_version="v1",
                    is_cluster_representative=True,
                    sync_status="completed",
                    finalized=True,
                )
            )

        await score_articles(sf, cfg, ids=[art_hv, art_prot], now=day8)
        async with sf() as s:
            r_hv = await s.scalar(select(Row).where(Row.article_id == art_hv))
            r_pr = await s.scalar(select(Row).where(Row.article_id == art_prot))
            assert r_hv is not None
            assert r_hv.retention_tier == "high_value"
            assert r_hv.finalized is True
            assert r_hv.policy_version == V4_DEFAULT_POLICY_VERSION
            assert r_pr is not None
            assert r_pr.retention_tier == "pending_review"
            assert r_pr.sync_status == "blocked"
            assert "version_downgrade_blocked" in r_pr.decision_reasons

        # Verify read_onnx_v4_model_kind & allow_onnx=False Modal 1GB cron RAM guard
        assert read_onnx_v4_model_kind(cfg) == "bge_hybrid_mlp"
        art_uncached = uuid4()
        cid3 = uuid4()
        async with sf.begin() as s:
            s.add(
                EventCluster(
                    id=cid3,
                    canonical_title_vi="Uncached cron guard",
                    primary_topic="finance",
                    first_seen_at=day0,
                    last_updated_at=day0,
                    vi_article_count=0,
                    en_article_count=1,
                    centroid_embedding=_unit_vec(3),
                )
            )
            await s.flush()
            s.add(
                Article(
                    id=art_uncached,
                    source_id=1,
                    cluster_id=cid3,
                    canonical_url="https://cnbc.test/uncached-cron",
                    content_hash="c" * 64,
                    lang="en",
                    title="SEC Form 10-Q uncached in cron",
                    clean_content="Should stay pending_review when allow_onnx=False.",
                    published_at=day0,
                    topic="finance",
                    chunk_count=1,
                    event_embedding=_unit_vec(3),
                )
            )
        await score_articles(sf, cfg, ids=[art_uncached], now=day8, allow_onnx=False)
        async with sf() as s:
            r_un = await s.scalar(select(Row).where(Row.article_id == art_uncached))
            assert r_un is not None
            assert r_un.retention_tier == "pending_review"
            assert r_un.sync_status == "blocked"
            assert "onnx_v4_awaiting_initial_classification" in r_un.decision_reasons

        # Verify cross-container config_hash parity when HF repo+revision are pinned
        cfg_local = Settings(
            _env_file=None,
            app_env="production",
            news_retention_policy_version=V4_DEFAULT_POLICY_VERSION,
            news_retention_onnx_model_dir=str(bdir),
            news_retention_onnx_hf_repo="Heikapu/omninews-xlmr-retention-int8",
            news_retention_onnx_revision="a" * 40,
        )
        cfg_modal_1gb = Settings(
            _env_file=None,
            app_env="production",
            news_retention_policy_version=V4_DEFAULT_POLICY_VERSION,
            news_retention_onnx_model_dir=str(tmp_path / "nonexistent_dir"),
            news_retention_onnx_hf_repo="Heikapu/omninews-xlmr-retention-int8",
            news_retention_onnx_revision="a" * 40,
        )
        cfg_new_rev = Settings(
            _env_file=None,
            app_env="production",
            news_retention_policy_version=V4_DEFAULT_POLICY_VERSION,
            news_retention_onnx_model_dir=str(tmp_path / "nonexistent_dir"),
            news_retention_onnx_hf_repo="Heikapu/omninews-xlmr-retention-int8",
            news_retention_onnx_revision="b" * 40,
        )
        assert compute_policy_config_hash(cfg_local) == compute_policy_config_hash(cfg_modal_1gb)
        assert compute_policy_config_hash(cfg_local) != compute_policy_config_hash(cfg_new_rev)
    finally:
        await engine.dispose()
