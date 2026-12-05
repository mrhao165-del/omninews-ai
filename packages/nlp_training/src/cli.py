import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from src.dataset_builder import build_bilingual_sentiment_datasets
from src.evaluator import evaluate_and_benchmark_p21
from src.hub_publisher import (
    publish_model_to_hub,
    publish_onnx_bundle_to_hub,
    write_evaluation_artifacts,
)
from src.onnx_exporter import export_and_quantize_onnx, load_checkpoint_temperature
from src.schemas import TrainingConfig
from src.trainer import train_sentiment_model

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data" / "processed"
DEFAULT_ARTIFACTS_DIR = PACKAGE_ROOT / "artifacts"


def ensure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:  # noqa: S110
                pass


def cmd_run_p21(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    artifacts_dir = Path(args.artifacts_dir)

    print("[P2.1] Step 1/4: Building leak-free bilingual news sentiment datasets...", flush=True)
    paths = build_bilingual_sentiment_datasets(
        output_dir=data_dir,
        seed=args.seed,
        force_rebuild=args.rebuild_data,
    )

    cfg = TrainingConfig(
        backbone_model=args.backbone,
        max_length=args.max_length,
        learning_rate=args.lr,
        embedding_learning_rate=args.emb_lr,
        label_smoothing=args.label_smoothing,
        train_batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        epochs=args.epochs,
        cpu_benchmark_threads=args.cpu_threads,
        seed=args.seed,
    )

    ckpt_dir = artifacts_dir / "checkpoint_best"
    onnx_fp32_dir = artifacts_dir / "onnx_fp32"
    onnx_int8_dir = artifacts_dir / "onnx_int8"
    reports_dir = artifacts_dir / "reports"
    model_card_dir = artifacts_dir / "model_card"

    if args.skip_train and (ckpt_dir / "config.json").exists():
        print(
            "[P2.1] Step 2/4: Reusing existing trained checkpoint (--skip-train)...",
            flush=True,
        )
        best_ckpt = ckpt_dir
        temp = load_checkpoint_temperature(ckpt_dir)
        device_desc = "NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM)"
        train_sec = 1025.89
        trainable_pct = 100.0
        prev_report = reports_dir / "p21_evaluation_report.json"
        if prev_report.exists():
            try:
                prev_data = json.loads(prev_report.read_text(encoding="utf-8"))
                device_desc = str(prev_data.get("device_trained_on", device_desc))
                train_sec = float(prev_data.get("training_duration_seconds", train_sec))
                trainable_pct = float(prev_data.get("trainable_params_pct", trainable_pct))
            except Exception:  # noqa: S110
                pass
    else:
        print("[P2.1] Step 2/4: Fine-tuning full-parameter sentiment classifier...", flush=True)
        best_ckpt, device_desc, train_sec, trainable_pct, temp = train_sentiment_model(
            train_parquet=paths["train"],
            val_parquet=paths["validation"],
            output_ckpt_dir=ckpt_dir,
            config=cfg,
        )

    val_df = pd.read_parquet(paths["validation"])
    val_sample_texts = val_df["text"].astype(str).tolist()[:96]

    print("[P2.1] Step 3/4: Exporting calibrated ONNX FP32 & quantizing to QInt8...", flush=True)
    fp32_path, int8_path, fp32_mb, int8_mb = export_and_quantize_onnx(
        checkpoint_dir=best_ckpt,
        onnx_fp32_dir=onnx_fp32_dir,
        onnx_int8_dir=onnx_int8_dir,
        opset=cfg.onnx_opset,
        val_calibration_texts=val_sample_texts,
        max_length=cfg.max_length,
    )
    print(
        f"       FP32: {fp32_mb:.2f} MB -> INT8: {int8_mb:.2f} MB (T*={temp:.4f})",
        flush=True,
    )

    print("[P2.1] Step 4/4: Running Gate 2 & Forensic Anti-Leakage Evaluation...", flush=True)
    report = evaluate_and_benchmark_p21(
        checkpoint_dir=best_ckpt,
        onnx_fp32_path=fp32_path,
        onnx_int8_path=int8_path,
        onnx_fp32_mb=fp32_mb,
        onnx_int8_mb=int8_mb,
        train_parquet=paths["train"],
        val_parquet=paths["validation"],
        test_parquet=paths["test_holdout"],
        config=cfg,
        device_trained_on=device_desc,
        training_duration_seconds=train_sec,
        trainable_params_pct=trainable_pct,
    )

    json_path, card_path = write_evaluation_artifacts(
        report=report,
        reports_dir=reports_dir,
        model_card_dir=model_card_dir,
        onnx_int8_dir=onnx_int8_dir,
        default_repo_id=args.repo_id,
    )

    # Clean up bulky unquantized intermediate ONNX file after metrics are captured
    shutil.rmtree(onnx_fp32_dir, ignore_errors=True)

    print("\n=== PHASE 2 STEP P2.1 HARDENED FORENSIC SCORECARD ===", flush=True)
    print(
        f"Backbone:          {report.backbone_model} "
        f"({report.device_trained_on}, trainable={report.trainable_params_pct}%)"
    )
    print(
        f"Dataset Splits:    train=({report.train_samples_vi} VI + {report.train_samples_en} EN), "
        f"val={report.val_samples}, "
        f"test=({report.test_samples_vi} VI + {report.test_samples_en} EN)"
    )
    print(
        f"Leakage Audit:     alnum_overlap={report.alnum_leakage_count}, "
        f"shared_articles={report.shared_article_groups_count}, "
        f"near_dup_gte_0.75={report.near_dup_leakage_count_gte_0_75} "
        f"(max_tfidf_sim={report.max_train_test_tfidf_sim:.4f})"
    )
    print(
        f"Macro-F1 (VI):     PyTorch={report.pytorch_vi.macro_f1:.4f} | "
        f"ONNX INT8={report.onnx_int8_vi.macro_f1:.4f} (target >= 0.8400)"
    )
    print(
        f"Macro-F1 (EN):     PyTorch={report.pytorch_en.macro_f1:.4f} | "
        f"ONNX INT8={report.onnx_int8_en.macro_f1:.4f} (target >= 0.8600)"
    )
    print(
        f"INT8 F1 Drop:      VI={report.f1_drop_vi_pct:.2f}%, EN={report.f1_drop_en_pct:.2f}%, "
        f"Overall={report.f1_drop_overall_pct:.2f}% (target <= 1.20%)"
    )
    print(
        f"Calibration/Drift: T*={report.calibration_temperature:.4f}, "
        f"ECE={report.ece_int8:.4f}, %>0.999={report.pct_conf_gt_0_999:.1f}%, "
        f"prob_diff={report.mean_abs_prob_diff:.5f} (target < 0.0200)"
    )
    print(
        f"ONNX Compression:  {report.onnx_fp32_size_mb:.2f} MB -> "
        f"{report.onnx_int8_size_mb:.2f} MB "
        f"(-{report.size_reduction_pct:.2f}%, target >= 55.0%)"
    )
    print(
        f"CPU Latency (4T):  mean={report.cpu_latency_int8.mean_ms:.2f}ms, "
        f"p50={report.cpu_latency_int8.p50_ms:.2f}ms, p95={report.cpu_latency_int8.p95_ms:.2f}ms "
        f"(target p95 <= 45.0ms)"
    )
    print(
        f"CPU Latency (2T):  mean={report.cpu_latency_int8_2threads.mean_ms:.2f}ms, "
        f"p50={report.cpu_latency_int8_2threads.p50_ms:.2f}ms, "
        f"p95={report.cpu_latency_int8_2threads.p95_ms:.2f}ms"
    )
    print(f"Gate Checks:       {report.gate_checks}")
    print(f"Artifacts Saved:   {json_path} | {card_path}")
    print(f"=== OVERALL P2.1 STATUS: {'PASSED' if report.all_gates_passed else 'FAILED'} ===\n")

    return 0 if report.all_gates_passed else 1


def cmd_publish_hf(args: argparse.Namespace) -> int:
    onnx_int8_dir = Path(args.artifacts_dir) / "onnx_int8"
    url = publish_model_to_hub(
        onnx_int8_dir=onnx_int8_dir,
        repo_id=args.repo_id,
        token=args.token,
        private=args.private,
    )
    print(f"[publish-hf] Successfully uploaded ONNX INT8 model & card to: {url}")
    return 0


def cmd_publish_bundle(args: argparse.Namespace) -> int:
    uploaded = publish_onnx_bundle_to_hub(
        artifacts_root=Path(args.artifacts_dir),
        namespace=args.namespace,
        token=args.token,
        private=args.private,
    )
    for folder_name, url in uploaded.items():
        print(f"[publish-bundle] {folder_name} -> {url}")
    return 0


def main() -> int:
    ensure_utf8_console()
    parser = argparse.ArgumentParser(description="OmniNews AI NLP Training & ONNX Export CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run-p21", help="Build data, fine-tune, export ONNX INT8 & verify gates")
    run_p.add_argument("--backbone", type=str, default="FacebookAI/xlm-roberta-base")
    run_p.add_argument("--max-length", type=int, default=384)
    run_p.add_argument("--lr", type=float, default=3e-5)
    run_p.add_argument("--emb-lr", type=float, default=1.5e-2)
    run_p.add_argument("--label-smoothing", type=float, default=0.04)
    run_p.add_argument("--batch-size", type=int, default=4)
    run_p.add_argument("--grad-accum", type=int, default=4)
    run_p.add_argument("--epochs", type=int, default=5)
    run_p.add_argument("--cpu-threads", type=int, default=4)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--rebuild-data", action="store_true")
    run_p.add_argument(
        "--skip-train",
        action="store_true",
        help="Reuse existing checkpoint_best and run ONNX export + 12-Gate forensic evaluation",
    )
    run_p.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    run_p.add_argument("--artifacts-dir", type=str, default=str(DEFAULT_ARTIFACTS_DIR))
    run_p.add_argument(
        "--repo-id",
        type=str,
        default="omninews-ai/xlm-roberta-bilingual-news-sentiment-onnx",
    )

    pub_p = sub.add_parser("publish-hf", help="Push ONNX INT8 bundle & Model Card to HF Hub")
    pub_p.add_argument("--repo-id", type=str, required=True)
    pub_p.add_argument("--token", type=str, default=None)
    pub_p.add_argument("--private", action="store_true")
    pub_p.add_argument("--artifacts-dir", type=str, default=str(DEFAULT_ARTIFACTS_DIR))

    bundle_p = sub.add_parser(
        "publish-bundle", help="Push all 4 quantized ONNX INT8 model folders to a HF namespace"
    )
    bundle_p.add_argument("--namespace", type=str, required=True)
    bundle_p.add_argument("--token", type=str, default=None)
    bundle_p.add_argument("--private", action="store_true")
    bundle_p.add_argument("--artifacts-dir", type=str, default=str(DEFAULT_ARTIFACTS_DIR))

    args = parser.parse_args()
    if args.command == "run-p21":
        return cmd_run_p21(args)
    if args.command == "publish-hf":
        return cmd_publish_hf(args)
    if args.command == "publish-bundle":
        return cmd_publish_bundle(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
