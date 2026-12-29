"""Head-to-head 5-Fold Group CV benchmark & single-shot sealed Unseen-100 ONNX evaluator."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
from numpy.typing import NDArray
from tokenizers import Tokenizer

from src.retention_bge_head import train_and_export_bge_hybrid_cv
from src.retention_calibrator import (
    compute_retention_metrics,
    predict_tiers_from_probs,
    softmax_np,
)
from src.retention_schemas import (
    RetentionCalibrationConfig,
    RetentionCandidateReport,
    RetentionEvalMetrics,
    RetentionTrainingConfig,
)
from src.retention_transformer_trainer import train_and_export_transformer_cv


def _candidate_rank_key(rep: RetentionCandidateReport) -> tuple[float, int, float]:
    """Composite OOF ranking favoring Spec 10 gates, INT8 parity, Macro-F1, and zero 30d loss."""
    m = rep.oof_metrics
    r7 = m.recall_gt_7d.val or 0.0
    p7 = m.precision_gt_7d.val or 0.0
    r30 = m.recall_30d.val or 0.0
    fpr = m.single_source_routine_fpr.val or 0.0
    dfp = m.duplicate_false_keep_rate.val or 0.0
    score = (
        1.5 * m.strict_gates_passed
        + 3.0 * m.macro_f1
        + 1.0 * r7
        + 1.0 * p7
        + 0.8 * r30
        - 1.0 * fpr
        - 0.8 * dfp
        - 0.12 * m.catastrophic_hv_to_std
    )
    # Hard quantization parity penalty: reject ONNX INT8 models with >2.0% F1 drift
    if rep.fp32_to_int8_max_f1_drop_pct > 2.0:
        score -= 5.0 + 0.5 * rep.fp32_to_int8_max_f1_drop_pct
    # Lightweight BGE-M3 hybrid head (< 2MB) gets a modest tie-breaker for Modal 1GB cron fit
    if rep.model_kind == "bge_hybrid_mlp":
        score += 0.08
    return (round(score, 4), m.strict_gates_passed, m.macro_f1)


def run_retention_5fold_benchmark(
    *,
    train_parquet: Path,
    artifacts_root: Path,
    config: RetentionTrainingConfig,
    candidates: tuple[str, ...] = ("bge_hybrid_mlp", "xlmr_int8", "mdeberta_v3_int8"),
    xlmr_backbone: str = "xlm-roberta-base",
    mdeberta_backbone: str = "microsoft/mdeberta-v3-base",
) -> dict[str, Any]:
    """Train & compare all requested ONNX candidates on 5-Fold CV and promote the single winner."""
    train_df = pd.read_parquet(train_parquet)
    cand_root = artifacts_root / "retention_candidates"
    cand_root.mkdir(parents=True, exist_ok=True)

    reports: list[RetentionCandidateReport] = []
    cal_by_name: dict[str, tuple[RetentionCalibrationConfig, Path]] = {}

    if "bge_hybrid_mlp" in candidates:
        print("[V4-CV] Running Candidate 1/3: BGE-M3 1024-d + 28f Hybrid MLP ONNX...", flush=True)
        out_dir = cand_root / "bge_hybrid_mlp"
        rep, cal, _ = train_and_export_bge_hybrid_cv(
            train_df=train_df,
            config=config,
            export_dir=out_dir,
        )
        reports.append(rep)
        cal_by_name[rep.candidate_name] = (cal, out_dir)

    if "xlmr_int8" in candidates:
        print(f"[V4-CV] Running Candidate 2/3: {xlmr_backbone} ONNX QInt8...", flush=True)
        out_dir = cand_root / "xlmr_int8"
        rep, cal, _ = train_and_export_transformer_cv(
            train_df=train_df,
            backbone_name=xlmr_backbone,
            model_kind="xlmr_int8",
            candidate_name="xlmr_retention_int8",
            config=config,
            export_dir=out_dir,
        )
        reports.append(rep)
        cal_by_name[rep.candidate_name] = (cal, out_dir)

    if "mdeberta_v3_int8" in candidates:
        print(f"[V4-CV] Running Candidate 3/3: {mdeberta_backbone} ONNX QInt8...", flush=True)
        out_dir = cand_root / "mdeberta_v3_int8"
        rep, cal, _ = train_and_export_transformer_cv(
            train_df=train_df,
            backbone_name=mdeberta_backbone,
            model_kind="mdeberta_v3_int8",
            candidate_name="mdeberta_v3_retention_int8",
            config=config,
            export_dir=out_dir,
        )
        reports.append(rep)
        cal_by_name[rep.candidate_name] = (cal, out_dir)

    if not reports:
        raise ValueError("No valid retention ONNX candidates were executed")

    reports.sort(key=_candidate_rank_key, reverse=True)
    winner = reports[0]
    winner_cal, winner_src_dir = cal_by_name[winner.candidate_name]

    # Promote winning ONNX bundle into canonical artifacts_root/retention_onnx_int8
    final_dir = artifacts_root / "retention_onnx_int8"
    if final_dir.exists():
        shutil.rmtree(final_dir)
    shutil.copytree(winner_src_dir, final_dir)

    summary = {
        "winner_candidate": winner.candidate_name,
        "winner_model_kind": winner.model_kind,
        "winner_bundle_dir": str(final_dir),
        "winner_calibration": winner_cal.model_dump(),
        "candidates": [r.model_dump() for r in reports],
    }
    reports_dir = artifacts_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "v4_onnx_5fold_cv_benchmark.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def evaluate_onnx_bundle_on_parquet(
    *,
    bundle_dir: Path,
    test_parquet: Path,
    cpu_threads: int = 2,
) -> tuple[RetentionEvalMetrics, dict[str, Any]]:
    """Run deterministic CPU ONNX inference on a sealed test parquet (ZERO re-tuning)."""
    cal_path = bundle_dir / "retention_calibration.json"
    cal = RetentionCalibrationConfig.model_validate_json(cal_path.read_text(encoding="utf-8"))
    onnx_path = bundle_dir / cal.onnx_filename
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX file missing: {onnx_path}")

    df = pd.read_parquet(test_parquet)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, cpu_threads)
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )

    probs_list: list[NDArray[np.float32]] = []
    lat_ms: list[float] = []

    if cal.model_kind == "bge_hybrid_mlp":
        embs = np.stack(df["embedding"].tolist(), axis=0).astype(np.float32)
        feats = np.stack(df["features"].tolist(), axis=0).astype(np.float32)
        for i in range(len(df)):
            t0 = time.perf_counter()
            out_p = sess.run(
                ["probs"], {"embedding": embs[i : i + 1], "features": feats[i : i + 1]}
            )[0]
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            probs_list.append(out_p.astype(np.float32))
    else:
        tok = Tokenizer.from_file(str(bundle_dir / "tokenizer.json"))
        tok.no_padding()
        tok.enable_truncation(max_length=cal.max_length)
        for txt in df["text"].astype(str).tolist():
            enc = tok.encode(txt)
            ids = np.array([enc.ids], dtype=np.int64)
            mask = np.ones_like(ids, dtype=np.int64)
            t0 = time.perf_counter()
            logits = sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            probs_list.append(softmax_np(logits.astype(np.float32)))

    probs = np.concatenate(probs_list, axis=0)
    preds = predict_tiers_from_probs(
        probs,
        p_keep_threshold=cal.p_keep_threshold,
        p_high_value_threshold=cal.p_high_value_threshold,
    )
    metrics = compute_retention_metrics(
        y_true=df["label_id"].to_numpy(dtype=np.int64),
        y_pred=preds,
        probs=probs,
        langs=df["lang"].astype(str).tolist(),
        categories=df["category"].astype(str).tolist(),
        is_single_source=df["is_single_source"].astype(bool).tolist(),
    )
    telemetry = {
        "bundle_dir": str(bundle_dir),
        "model_kind": cal.model_kind,
        "backbone_name": cal.backbone_name,
        "onnx_sha256": cal.onnx_sha256,
        "p_keep_threshold": cal.p_keep_threshold,
        "p_high_value_threshold": cal.p_high_value_threshold,
        "cpu_p50_ms": round(float(np.percentile(lat_ms, 50)), 2) if lat_ms else 0.0,
        "cpu_p95_ms": round(float(np.percentile(lat_ms, 95)), 2) if lat_ms else 0.0,
    }
    return metrics, telemetry
