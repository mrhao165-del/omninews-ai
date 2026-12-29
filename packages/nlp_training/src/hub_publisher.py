import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from src.retention_schemas import RetentionCalibrationConfig
from src.schemas import P21EvaluationReport


def render_model_card_markdown(report: P21EvaluationReport, repo_id: str) -> str:
    """Generate a Hugging Face Hub Model Card with empirical & forensic Gate 2 metrics."""
    max_drop = max(report.f1_drop_vi_pct, report.f1_drop_en_pct, report.f1_drop_overall_pct)
    lat_fp32_str = (
        f"{report.cpu_latency_fp32.p50_ms:.1f}ms / {report.cpu_latency_fp32.p95_ms:.1f}ms"
    )
    lat_int8_str = (
        f"{report.cpu_latency_int8.p50_ms:.1f}ms / {report.cpu_latency_int8.p95_ms:.1f}ms"
    )
    lat_2t_str = (
        f"{report.cpu_latency_int8_2threads.p50_ms:.1f}ms / "
        f"{report.cpu_latency_int8_2threads.p95_ms:.1f}ms"
    )
    lines = [
        "---",
        "language:",
        "  - vi",
        "  - en",
        "license: mit",
        "library_name: onnx",
        f"base_model: {report.backbone_model}",
        "tags:",
        "  - sentiment-analysis",
        "  - financial-news",
        "  - cross-lingual",
        "  - vietnamese",
        "  - onnx",
        "  - int8-quantization",
        "  - calibrated",
        "  - omninews-ai",
        "pipeline_tag: text-classification",
        "---",
        "",
        f"# {repo_id.split('/')[-1]} — Bilingual (VI + EN) News Sentiment Classifier (ONNX INT8)",
        "",
        f"Full-parameter fine-tuned **`{report.backbone_model}`** "
        f"(`{report.trainable_params_pct}%` "
        "trainable parameters, Temperature-Scaled & exported to **ONNX Runtime Dynamic QInt8**) "
        "for real-time cross-lingual Vietnamese (`vi`) and English (`en`) news sentiment analysis "
        "in **OmniNews AI**.",
        "",
        "## Label Schema",
        "| Label ID | Label Name | Description |",
        "| :--- | :--- | :--- |",
        "| `0` | `negative` | Rủi ro, suy giảm, thua lỗ, khủng hoảng, thông tin tiêu cực |",
        "| `1` | `neutral` | Thông tin khách quan, công bố chính sách/lịch trình trung lập |",
        "| `2` | `positive` | Tăng trưởng, đột phá công nghệ, kết quả kinh doanh tích cực |",
        "",
        "## Empirical & Forensic Evaluation "
        f"(Untouched Human Holdout: {report.test_samples_vi} VI + {report.test_samples_en} EN)",
        "",
        "| Metric | PyTorch FP32 | ONNX INT8 (Quantized) | Gate 2 Target |",
        "| :--- | :--- | :--- | :--- |",
        f"| **Vietnamese Macro-F1 (`vi`)** | `{report.pytorch_vi.macro_f1:.4f}` | "
        f"**`{report.onnx_int8_vi.macro_f1:.4f}`** | `>= 0.8400` |",
        f"| **English Macro-F1 (`en`)** | `{report.pytorch_en.macro_f1:.4f}` | "
        f"**`{report.onnx_int8_en.macro_f1:.4f}`** | `>= 0.8600` |",
        f"| **Overall Macro-F1** | `{report.pytorch_overall.macro_f1:.4f}` | "
        f"**`{report.onnx_int8_overall.macro_f1:.4f}`** | — |",
        f"| **Max F1 Drop (FP32 → INT8)** | — | **`{max_drop:.2f}%`** | `<= 1.20%` |",
        f"| **Mean Abs Probability Drift** | — | **`{report.mean_abs_prob_diff:.5f}`** | "
        "`< 0.0200` |",
        f"| **Calibration (`T*` / 10-bin ECE)** | `T*={report.calibration_temperature:.4f}` | "
        f"**`ECE={report.ece_int8:.4f}`** | `ECE < 0.0800` |",
        f"| **Model Size (MB)** | `{report.onnx_fp32_size_mb:.2f} MB` | "
        f"**`{report.onnx_int8_size_mb:.2f} MB` (`-{report.size_reduction_pct:.1f}%`)** | "
        "`>= 55.0%` reduction |",
        f"| **CPU Latency 4-Thread (p50 / p95)** | `{lat_fp32_str}` | "
        f"**`{lat_int8_str}`** | `p95 <= 45.0ms` |",
        f"| **CPU Latency 2-vCPU Cloud (p50 / p95)** | — | **`{lat_2t_str}`** | Telemetry |",
        "",
        "## Anti-Leakage & Data Integrity Verification",
        f"- **Exact & Punctuation-Agnostic Overlap:** `{report.alnum_leakage_count}` collisions.",
        f"- **Shared Article Group IDs (`id_ban_tin`):** `{report.shared_article_groups_count}`.",
        f"- **Near-Duplicate Pairs (`TF-IDF Cosine >= 0.75`):** "
        f"`{report.near_dup_leakage_count_gte_0_75}` "
        f"(max cross-split similarity = `{report.max_train_test_tfidf_sim:.4f}`).",
        "- **Zero AI Filtering on Validation/Test:** `100%` untouched human labels.",
        f"- **Splits:** Train = `{report.train_samples_vi}` VI + `{report.train_samples_en}` EN; "
        f"Validation = `{report.val_samples}`; Hardware = `{report.device_trained_on}` "
        f"(`{report.training_duration_seconds:.1f}s`).",
        "",
        "## Quickstart (ONNX Runtime CPU Inference)",
        "",
        "```python",
        "import numpy as np",
        "import onnxruntime as ort",
        "from transformers import AutoTokenizer",
        "",
        "# Or local './artifacts/onnx_int8'",
        f'MODEL_DIR = "{repo_id}"',
        'ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}',
        "",
        "tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)",
        'session = ort.InferenceSession(f"{MODEL_DIR}/model_int8.onnx", '
        'providers=["CPUExecutionProvider"])',
        "",
        'text = "FPT báo lãi kỷ lục nhờ mảng dịch vụ AI tại Nhật Bản và Mỹ."',
        'enc = tokenizer(text, truncation=True, max_length=384, return_tensors="np")',
        "logits = session.run(",
        '    ["logits"],',
        "    {",
        '        "input_ids": enc["input_ids"].astype(np.int64),',
        '        "attention_mask": enc["attention_mask"].astype(np.int64),',
        "    },",
        ")[0][0]",
        "probs = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()",
        "pred_id = int(np.argmax(probs))",
        "print(ID2LABEL[pred_id], float(probs[pred_id]))",
        "```",
        "",
    ]
    return "\n".join(lines)


def write_evaluation_artifacts(
    report: P21EvaluationReport,
    reports_dir: Path,
    model_card_dir: Path,
    onnx_int8_dir: Path,
    default_repo_id: str = "omninews-ai/xlm-roberta-bilingual-news-sentiment-onnx",
) -> tuple[Path, Path]:
    """Persist JSON report and Hugging Face README Model Card."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    model_card_dir.mkdir(parents=True, exist_ok=True)

    json_path = reports_dir / "p21_evaluation_report.json"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    card_md = render_model_card_markdown(report, default_repo_id)
    card_path = model_card_dir / "README.md"
    card_path.write_text(card_md, encoding="utf-8")

    if onnx_int8_dir.exists():
        (onnx_int8_dir / "README.md").write_text(card_md, encoding="utf-8")

    return json_path, card_path


def publish_model_to_hub(
    onnx_int8_dir: Path,
    repo_id: str,
    token: str | None = None,
    private: bool = False,
) -> str:
    """Upload the self-contained ONNX INT8 model folder and Model Card to Hugging Face Hub."""
    resolved_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not resolved_token:
        raise RuntimeError(
            "Missing Hugging Face write token. Set HF_TOKEN in environment or pass --token."
        )
    if not (onnx_int8_dir / "model_int8.onnx").exists():
        raise FileNotFoundError(f"ONNX INT8 model not found in {onnx_int8_dir}")

    api = HfApi(token=resolved_token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    msg = "Upload calibrated full-param bilingual news sentiment ONNX INT8 model + card"
    url: str = api.upload_folder(
        repo_id=repo_id,
        folder_path=str(onnx_int8_dir),
        repo_type="model",
        commit_message=msg,
    )
    return url


_BUNDLE_FOLDER_TO_SUFFIX: tuple[tuple[str, str], ...] = (
    ("onnx_int8", "omninews-xlmr-sentiment-int8"),
    ("gliner_int8", "omninews-gliner-multi-int8"),
    ("bge_m3_int8", "omninews-bge-m3-int8"),
    ("reranker_int8", "omninews-bge-reranker-v2-m3-int8"),
)


def publish_onnx_bundle_to_hub(
    artifacts_root: Path,
    namespace: str,
    token: str | None = None,
    private: bool = False,
) -> dict[str, str]:
    """Upload all 4 quantized ONNX INT8 model folders under artifacts_root to HF Hub."""
    clean_ns = namespace.strip().strip("/")
    if not clean_ns:
        raise ValueError("Hugging Face namespace/username must not be empty.")

    resolved_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not resolved_token:
        raise RuntimeError(
            "Missing Hugging Face write token. Set HF_TOKEN in environment or pass --token."
        )

    api = HfApi(token=resolved_token)
    uploaded: dict[str, str] = {}
    for folder_name, repo_suffix in _BUNDLE_FOLDER_TO_SUFFIX:
        local_dir = artifacts_root / folder_name
        if not (local_dir / "model_int8.onnx").exists():
            raise FileNotFoundError(f"Missing model_int8.onnx in {local_dir}")
        repo_id = f"{clean_ns}/{repo_suffix}"
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        url: str = api.upload_folder(
            repo_id=repo_id,
            folder_path=str(local_dir),
            repo_type="model",
            commit_message=f"Upload OmniNews AI ONNX INT8 artifact ({folder_name})",
        )
        uploaded[folder_name] = url
    return uploaded


_RETENTION_UPLOAD_ALLOW_PATTERNS: list[str] = [
    "model_int8.onnx",
    "model.onnx",
    "retention_calibration.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "README.md",
]


def render_retention_model_card_markdown(
    cal: RetentionCalibrationConfig,
    repo_id: str,
    *,
    benchmark_summary: dict[str, Any] | None = None,
    unseen_report: dict[str, Any] | None = None,
) -> str:
    """Render a factual Hugging Face Model Card for v4-onnx-01 (zero raw news text)."""
    cv_rows: list[str] = []
    if benchmark_summary and isinstance(benchmark_summary.get("candidates"), list):
        for cand in benchmark_summary["candidates"]:
            m = cand.get("oof_metrics", {})
            cv_rows.append(
                f"| `{cand.get('candidate_name', '')}` | "
                f"`{cand.get('fp32_to_int8_max_f1_drop_pct', 0.0):.2f}%` | "
                f"`{m.get('exact_accuracy', 0.0) * 100:.1f}%` | "
                f"`{m.get('macro_f1', 0.0):.4f}` | "
                f"`{m.get('ece', 0.0):.4f}` | "
                f"`{cand.get('onnx_size_mb', 0.0):.1f} MB` | "
                f"`{cand.get('cpu_p95_ms', 0.0):.1f} ms` |"
            )

    unseen_block: list[str] = []
    if unseen_report and isinstance(unseen_report.get("metrics"), dict):
        um = unseen_report["metrics"]
        ut = unseen_report.get("telemetry", {})
        r7 = (um.get("recall_gt_7d", {}).get("val") or 0.0) * 100.0
        p7 = (um.get("precision_gt_7d", {}).get("val") or 0.0) * 100.0
        r30 = (um.get("recall_30d", {}).get("val") or 0.0) * 100.0
        dfp = (um.get("duplicate_false_keep_rate", {}).get("val") or 0.0) * 100.0
        ss_vi = (um.get("single_source_recall_vi", {}).get("val") or 0.0) * 100.0
        ss_en = (um.get("single_source_recall_en", {}).get("val") or 0.0) * 100.0
        unseen_block = [
            "## Single-Shot Zero-Leakage Sealed `Unseen-100` (50 VI + 50 EN)",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| **Exact 3-Way Accuracy** | `{um.get('exact_accuracy', 0.0) * 100:.1f}%` |",
            f"| **Recall `>7d`** | `{r7:.1f}%` (`VI {ss_vi:.1f}%` / `EN {ss_en:.1f}%`) |",
            f"| **Precision `>7d`** | `{p7:.1f}%` |",
            f"| **Recall `30d`** | `{r30:.1f}%` |",
            f"| **Duplicate False-Keep** | `{dfp:.1f}%` |",
            f"| **Catastrophic `30d → 7d` Loss** | `{um.get('catastrophic_hv_to_std', 0)}` |",
            f"| **False `7d → 30d` Promotion** | `{um.get('false_std_to_hv', 0)}` |",
            f"| **10-bin ECE** | `{um.get('ece', 0.0):.4f}` |",
            f"| **CPU Latency (p50 / p95)** | `{ut.get('cpu_p50_ms', 0.0):.1f} ms` / "
            f"`{ut.get('cpu_p95_ms', 0.0):.1f} ms` |",
            "",
        ]

    lines = [
        "---",
        "language:",
        "  - vi",
        "  - en",
        "license: mit",
        "library_name: onnx",
        f"base_model: {cal.backbone_name}",
        "tags:",
        "  - text-classification",
        "  - cross-lingual",
        "  - vietnamese",
        "  - news-retention",
        "  - onnx",
        "  - int8-quantization",
        "  - calibrated",
        "  - omninews-ai",
        "pipeline_tag: text-classification",
        "---",
        "",
        f"# {repo_id.split('/')[-1]} — Bilingual News Retention (`{cal.policy_version}`)",
        "",
        f"Supervised fine-tuned **`{cal.backbone_name}`** (`{cal.model_kind}`), "
        f"temperature-scaled (`T* = {cal.temperature:.2f}`) and exported to **ONNX Runtime "
        "Outlier-Aware Dynamic QInt8** for zero-LLM bilingual (`vi` + `en`) news retention tier "
        "classification in **OmniNews AI**.",
        "",
        "## Retention Tier Schema",
        "| Label ID | Tier | Retention Window | Calibration Threshold |",
        "| :---: | :--- | :---: | :--- |",
        "| `0` | `standard` | 7 days | default |",
        (
            f"| `1` | `important` | 14 days | "
            f"`P(important) + P(high_value) >= {cal.p_keep_threshold}` |"
        ),
        f"| `2` | `high_value` | 30 days | `P(high_value) >= {cal.p_high_value_threshold}` |",
        "",
        f"- **ONNX Artifact:** `{cal.onnx_filename}` (`SHA-256: {cal.onnx_sha256[:16]}...`)",
        (
            f"- **Max Sequence Length:** `{cal.max_length}` tokens "
            "(`[LANG] [CLUSTER] Title/Lead/Body`)"
        ),
        "",
    ]
    if cv_rows:
        lines.extend(
            [
                "## 5-Fold `StratifiedGroupKFold` OOF Benchmark (`N = 469`, Zero Cluster Leakage)",
                "",
                "| Candidate | INT8 `ΔF1` | OOF Acc | OOF Macro-F1 | ECE | Size | CPU p95 |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
                *cv_rows,
                "",
            ]
        )
    lines.extend(unseen_block)
    lines.extend(
        [
            "## Governance Note",
            "- Deployed under OmniNews AI Shadow Mode 72h with "
            "`NEWS_RETENTION_DELETE_ENABLED=false` "
            "and fail-closed `pending_review` guards prior to any deletion approval.",
            "",
        ]
    )
    return "\n".join(lines)


def publish_retention_onnx_to_hub(
    *,
    bundle_dir: Path,
    repo_id: str,
    token: str | None = None,
    private: bool = False,
    benchmark_report_path: Path | None = None,
    unseen_report_path: Path | None = None,
) -> tuple[str, str]:
    """Upload the v4-onnx-01 retention ONNX bundle & Model Card and return (url, commit_sha)."""
    resolved_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not resolved_token:
        raise RuntimeError(
            "Missing Hugging Face write token. Set HF_TOKEN in environment or pass --token."
        )
    cal_path = bundle_dir / "retention_calibration.json"
    if not cal_path.is_file():
        raise FileNotFoundError(f"retention_calibration.json not found in {bundle_dir}")
    cal = RetentionCalibrationConfig.model_validate_json(cal_path.read_text(encoding="utf-8"))
    onnx_file = bundle_dir / cal.onnx_filename
    if not onnx_file.is_file():
        raise FileNotFoundError(f"ONNX weights missing: {onnx_file}")

    bench_data: dict[str, Any] | None = (
        json.loads(benchmark_report_path.read_text(encoding="utf-8"))
        if benchmark_report_path is not None and benchmark_report_path.is_file()
        else None
    )
    unseen_data: dict[str, Any] | None = (
        json.loads(unseen_report_path.read_text(encoding="utf-8"))
        if unseen_report_path is not None and unseen_report_path.is_file()
        else None
    )
    card_md = render_retention_model_card_markdown(
        cal,
        repo_id,
        benchmark_summary=bench_data,
        unseen_report=unseen_data,
    )
    (bundle_dir / "README.md").write_text(card_md, encoding="utf-8")

    api = HfApi(token=resolved_token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    commit_info: Any = api.upload_folder(
        repo_id=repo_id,
        folder_path=str(bundle_dir),
        repo_type="model",
        allow_patterns=_RETENTION_UPLOAD_ALLOW_PATTERNS,
        commit_message=f"Upload OmniNews AI {cal.policy_version} ({cal.model_kind}) ONNX INT8",
    )
    commit_url = str(getattr(commit_info, "commit_url", commit_info))
    commit_oid = str(getattr(commit_info, "oid", "") or "")
    if not commit_oid:
        info = api.model_info(repo_id=repo_id)
        commit_oid = str(getattr(info, "sha", "") or "")
    if not commit_oid:
        raise RuntimeError(f"Could not resolve immutable HF commit SHA for {repo_id}")
    return commit_url, commit_oid
