import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, BertTokenizerFast

from src.dataset_builder import (
    _purge_cross_split_near_duplicates,
    canonical_similarity_text,
    fingerprint_text,
    normalize_news_text,
)
from src.evaluator import audit_split_leakage, compute_expected_calibration_error
from src.hub_publisher import render_model_card_markdown
from src.onnx_exporter import export_and_quantize_onnx
from src.schemas import (
    ID_TO_LABEL,
    LABEL_TO_ID,
    LatencyBenchmark,
    P21EvaluationReport,
    SplitMetrics,
)
from src.trainer import (
    LengthBucketBatchSampler,
    compute_class_weights,
    fit_temperature_on_validation,
)


def test_normalize_and_wire_prefix_fingerprinting_catch_leakage_variants() -> None:
    raw = "tổng_cục thuế ban_hành công_văn mới https://t.co/xyz123   về giá_trị gia_tăng"
    cleaned = normalize_news_text(raw, replace_word_underscores=True)
    assert cleaned == "tổng cục thuế ban hành công văn mới về giá trị gia tăng"

    # Must match across punctuation, spacing, UPDATE prefixes, and stock cashtags!
    assert fingerprint_text("*Eximbank biến động nhân sự!") == fingerprint_text(
        "* Eximbank biến động nhân sự"
    )
    assert fingerprint_text("UPDATE 1-PSA trade unions give the nod to merger") == fingerprint_text(
        "PSA trade unions give the nod to merger"
    )
    assert fingerprint_text("$ICPT - FDA OKs Intercept NDA") == fingerprint_text(
        "FDA OKs Intercept NDA"
    )
    assert canonical_similarity_text("$AAPL $MSFT - Tech rallies") == "tech rallies"


def test_near_duplicate_and_article_group_leakage_auditor() -> None:
    train_df = pd.DataFrame(
        [
            {
                "text": "Alma Media net sales in 2009 totalled MEUR 307.8 with operating margin",
                "lang": "en",
                "article_group_id": "g1",
            },
            {
                "text": "Completely unrelated semiconductor foundry expansion in Arizona",
                "lang": "en",
                "article_group_id": "g2",
            },
        ]
    )
    test_df = pd.DataFrame(
        [
            {
                "text": "The company net sales in 2009 totalled MEUR 307.8 with operating margin",
                "lang": "en",
                "article_group_id": "g3",
            }
        ]
    )
    val_df = pd.DataFrame(columns=["text", "lang", "article_group_id"])

    purged_train = _purge_cross_split_near_duplicates(train_df, test_df, sim_threshold=0.72)
    assert len(purged_train) == 1
    assert "semiconductor" in str(purged_train.iloc[0]["text"])

    alnum_leak, grp_leak, near_dup, max_sim = audit_split_leakage(purged_train, val_df, test_df)
    assert alnum_leak == 0
    assert grp_leak == 0
    assert near_dup == 0
    assert max_sim < 0.75


def test_class_weights_and_temperature_calibration() -> None:
    labels = [0] * 10 + [1] * 50 + [2] * 20
    weights = compute_class_weights(labels)
    assert weights.shape == (3,)
    assert abs(float(weights.mean().item()) - 1.0) < 1e-5
    assert float(weights[0]) > float(weights[2]) > float(weights[1])

    # Overconfident logits (scale=6.0 with 20% errors) require T* > 1.0
    logits = torch.tensor(
        [[6.0, -3.0, -3.0]] * 8 + [[6.0, -3.0, -3.0]] * 2,
        dtype=torch.float32,
    )
    y_val = torch.tensor([0] * 8 + [1] * 2, dtype=torch.long)
    t_star = fit_temperature_on_validation(logits, y_val)
    assert t_star > 1.2

    probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1]], dtype=np.float64)
    ece = compute_expected_calibration_error(probs, np.array([0, 1]))
    assert 0.0 <= ece <= 0.25


def test_length_bucket_sampler_covers_all_indices_without_duplicates() -> None:
    lengths = [12 + (i * 7) % 140 for i in range(95)]
    sampler = LengthBucketBatchSampler(lengths=lengths, batch_size=16, seed=42, mega_batches=2)
    batches = list(sampler)
    assert len(batches) == 6
    flattened = [idx for batch in batches for idx in batch]
    assert sorted(flattened) == list(range(95))


def test_calibrated_onnx_export_and_int8_quantization_roundtrip(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "tiny_ckpt"
    ckpt_dir.mkdir()

    vocab_file = ckpt_dir / "vocab.txt"
    vocab_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "omni", "news", "ai", "tốt"]
    vocab_file.write_text("\n".join(vocab_tokens), encoding="utf-8")

    tokenizer = BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=True)
    tokenizer.save_pretrained(ckpt_dir)

    cfg = AutoConfig.from_pretrained(
        "bert-base-uncased",
        vocab_size=len(vocab_tokens),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        num_labels=3,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )
    model = AutoModelForSequenceClassification.from_config(cfg)
    model.save_pretrained(ckpt_dir)
    (ckpt_dir / "calibration.json").write_text(json.dumps({"temperature": 1.5}), encoding="utf-8")

    fp32_path, int8_path, fp32_mb, int8_mb = export_and_quantize_onnx(
        checkpoint_dir=ckpt_dir,
        onnx_fp32_dir=tmp_path / "fp32",
        onnx_int8_dir=tmp_path / "int8",
        opset=17,
        val_calibration_texts=["omni news ai tốt", "omni news"],
        max_length=32,
    )
    assert fp32_path.exists()
    assert int8_path.exists()
    assert (tmp_path / "int8" / "calibration.json").exists()
    assert fp32_mb >= 0.0
    assert int8_mb >= 0.0

    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    enc = tokenizer("omni news ai tốt", return_tensors="np")
    logits = sess.run(
        ["logits"],
        {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        },
    )[0]
    assert logits.shape == (1, 3)


def test_render_model_card_contains_forensic_benchmarks() -> None:
    dummy_split = SplitMetrics(
        sample_count=500,
        accuracy=0.89,
        macro_f1=0.88,
        weighted_f1=0.89,
        per_class_f1={"negative": 0.87, "neutral": 0.89, "positive": 0.88},
        confusion_matrix=[[150, 10, 5], [8, 160, 7], [6, 9, 145]],
    )
    dummy_lat = LatencyBenchmark(
        num_docs=100,
        intra_op_threads=4,
        mean_ms=19.2,
        p50_ms=17.5,
        p95_ms=31.4,
        p99_ms=36.0,
        min_ms=11.2,
        max_ms=39.0,
    )
    report = P21EvaluationReport(
        backbone_model="FacebookAI/xlm-roberta-base",
        device_trained_on="RTX 3050",
        training_duration_seconds=580.0,
        trainable_params_pct=100.0,
        calibration_temperature=1.35,
        train_samples_vi=7000,
        train_samples_en=7000,
        val_samples=1600,
        test_samples_vi=500,
        test_samples_en=500,
        alnum_leakage_count=0,
        shared_article_groups_count=0,
        near_dup_leakage_count_gte_0_75=0,
        max_train_test_tfidf_sim=0.6812,
        ece_int8=0.0312,
        pct_conf_gt_0_999=1.4,
        pytorch_vi=dummy_split,
        pytorch_en=dummy_split,
        pytorch_overall=dummy_split,
        onnx_int8_vi=dummy_split,
        onnx_int8_en=dummy_split,
        onnx_int8_overall=dummy_split,
        f1_drop_vi_pct=0.2,
        f1_drop_en_pct=0.1,
        f1_drop_overall_pct=0.15,
        mean_abs_prob_diff=0.0112,
        onnx_fp32_size_mb=1060.89,
        onnx_int8_size_mb=284.0,
        size_reduction_pct=73.23,
        cpu_latency_fp32=dummy_lat,
        cpu_latency_int8=dummy_lat,
        cpu_latency_int8_2threads=dummy_lat,
        qualitative_predictions=[],
        gate_checks={"all": True},
        all_gates_passed=True,
    )
    md = render_model_card_markdown(report, "user/omninews-sentiment-onnx")
    assert "library_name: onnx" in md
    assert "0.8800" in md
    assert "31.4ms" in md
    assert "ECE=0.0312" in md


def test_live_parquet_splits_and_four_int8_onnx_bundles_if_present() -> None:
    """Re-verify zero data leakage on persisted Parquet splits & check all 4 INT8 ONNX bundles."""
    pkg_root = Path(__file__).resolve().parents[1]
    found_holdouts = list(pkg_root.rglob("test_benchmark_1000.parquet"))
    if found_holdouts:
        data_dir = found_holdouts[0].parent
        tr = pd.read_parquet(data_dir / "train.parquet")
        va = pd.read_parquet(data_dir / "validation.parquet")
        te = pd.read_parquet(data_dir / "test_benchmark_1000.parquet")
        assert len(te[te["lang"] == "vi"]) == 500
        assert len(te[te["lang"] == "en"]) == 500
        alnum_lk, grp_lk, near_lk, max_sim = audit_split_leakage(tr, va, te)
        assert alnum_lk == 0
        assert grp_lk == 0
        assert near_lk == 0
        assert max_sim < 0.75

    art_dir = pkg_root / "artifacts"
    for sub in ("onnx_int8", "gliner_int8", "bge_m3_int8", "reranker_int8"):
        mdl = art_dir / sub / "model_int8.onnx"
        if mdl.exists():
            assert (art_dir / sub / "tokenizer.json").exists()
            assert mdl.stat().st_size > 50 * 1024 * 1024
