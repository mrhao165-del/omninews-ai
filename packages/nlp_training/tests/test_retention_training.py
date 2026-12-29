"""Offline unit & parity tests for supervised retention ONNX training pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.retention_benchmark import evaluate_onnx_bundle_on_parquet
from src.retention_bge_head import train_and_export_bge_hybrid_cv
from src.retention_features import (
    NUM_RETENTION_FEATURES,
    extract_retention_features,
    format_retention_transformer_text,
)
from src.retention_schemas import RetentionTrainingConfig


def test_retention_features_shape_and_transformer_formatting() -> None:
    vec = extract_retention_features(
        lang="vi",
        title="[Interactive]: Toàn cảnh kinh tế 11 tháng",
        lead_excerpt="Tóm tắt số liệu Cục Thống kê.",
        clean_content="Theo Bloomberg, tổng kim ngạch đạt 12,5 tỷ USD tăng 14,2%.",
        entities_count=4,
        cluster_size_causal=2,
        distinct_publishers_causal=2,
        is_earliest_in_cluster=False,
        has_earlier_peer=True,
        max_earlier_peer_cos=0.91,
        max_same_lang_earlier_cos=0.88,
        max_peer_body_chars=3000,
        has_cross_lingual_peer=True,
    )
    assert vec.shape == (NUM_RETENTION_FEATURES,)
    assert vec.dtype == np.float32
    assert vec[0] == 1.0  # is_vi
    assert vec[14] == 1.0  # has_wire_repost_marker
    assert vec[17] == 1.0  # has_shell_marker ([Interactive])

    txt = format_retention_transformer_text(
        lang="en",
        title="Formal complexity proof",
        lead_excerpt="We prove an NP-hardness bound.",
        clean_content="In this paper we analyze tokenization complexity " * 80,
        cluster_size_causal=1,
        max_earlier_peer_cos=0.0,
        has_earlier_peer=False,
    )
    assert "[LANG=en] [CLUSTER=1]" in txt
    assert "..." in txt


def test_bge_hybrid_cv_export_and_onnx_eval_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    rows = []
    # Build linearly separable synthetic 3-tier bilingual dataset (45 samples, 3 folds)
    centers = {
        0: rng.standard_normal(1024),
        1: rng.standard_normal(1024),
        2: rng.standard_normal(1024),
    }
    for k in centers:
        centers[k] = (centers[k] / np.linalg.norm(centers[k])).astype(np.float32)

    cats = {0: "ordinary", 1: "valuable_single_source", 2: "valuable_single_source"}
    tiers = {0: "standard", 1: "important", 2: "high_value"}
    for i in range(45):
        lbl = i % 3
        lang = "vi" if i % 2 == 0 else "en"
        emb = centers[lbl] + 0.25 * rng.standard_normal(1024).astype(np.float32)
        emb = (emb / np.linalg.norm(emb)).astype(np.float32)
        feats = np.zeros(NUM_RETENTION_FEATURES, dtype=np.float32)
        feats[0] = 1.0 if lang == "vi" else 0.0
        feats[1] = 1.0 if lang == "en" else 0.0
        feats[2] = float(lbl + 5.0)
        feats[11] = 1.0 if lbl == 2 else 0.0
        feats[21] = 1.0
        rows.append(
            {
                "article_id": f"art-{i}",
                "event_group_id": f"grp-{i}",
                "canonical_url": f"https://example.test/{i}",
                "lang": lang,
                "source_slug": "vnexpress_sohoa" if lang == "vi" else "arxiv_cs_ai",
                "publisher": "vnexpress" if lang == "vi" else "arxiv",
                "category": "duplicate" if (lbl == 0 and i < 9) else cats[lbl],
                "tier": tiers[lbl],
                "label_id": lbl,
                "is_single_source": True,
                "cluster_size_causal": 1,
                "text": f"Sample article {i}",
                "embedding": emb.tolist(),
                "features": feats.tolist(),
                "fold": (i // 3) % 3,
            }
        )
    df = pd.DataFrame(rows)
    test_pq = tmp_path / "test.parquet"
    df.to_parquet(test_pq, index=False)

    cfg = RetentionTrainingConfig(n_folds=3, bge_epochs=12, bge_batch_size=16)
    bundle_dir = tmp_path / "bundle"
    rep, cal, oof_probs = train_and_export_bge_hybrid_cv(
        train_df=df, config=cfg, export_dir=bundle_dir
    )
    assert oof_probs.shape == (45, 3)
    assert rep.oof_metrics.macro_f1 >= 0.85
    assert (bundle_dir / cal.onnx_filename).is_file()
    assert (bundle_dir / "retention_calibration.json").is_file()

    eval_metrics, telem = evaluate_onnx_bundle_on_parquet(
        bundle_dir=bundle_dir, test_parquet=test_pq
    )
    assert eval_metrics.macro_f1 >= 0.90
    assert telem["model_kind"] == "bge_hybrid_mlp"
