import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForSequenceClassification, PreTrainedTokenizerBase

from src.dataset_builder import canonical_similarity_text, fingerprint_text
from src.onnx_exporter import load_checkpoint_calibration
from src.schemas import (
    ID_TO_LABEL,
    LatencyBenchmark,
    P21EvaluationReport,
    SplitMetrics,
    TrainingConfig,
)
from src.trainer import forward_pooled_logits, load_multilingual_tokenizer

QUALITATIVE_NEWS_PROBES: list[dict[str, str]] = [
    {
        "lang": "vi",
        "expected": "positive",
        "text": (
            "Lợi nhuận ròng quý 3 của FPT tăng trưởng 21%, mảng dịch vụ AI và điện toán đám mây "
            "tại thị trường Nhật Bản bứt phá kỷ lục."
        ),
    },
    {
        "lang": "vi",
        "expected": "negative",
        "text": (
            "Cổ phiếu công nghệ đồng loạt bị bán tháo mạnh, nhiều doanh nghiệp xuất khẩu đối mặt "
            "nguy cơ thua lỗ nặng do chi phí vận tải tăng vọt."
        ),
    },
    {
        "lang": "vi",
        "expected": "neutral",
        "text": (
            "Ngân hàng Nhà nước ban hành thông tư quy định lộ trình cập nhật sinh trắc học đối với "
            "tài khoản thanh toán doanh nghiệp từ tháng 12."
        ),
    },
    {
        "lang": "en",
        "expected": "positive",
        "text": (
            "TSMC reported better-than-expected quarterly revenue as surging demand for AI server "
            "accelerators lifted wafer shipments by 34%."
        ),
    },
    {
        "lang": "en",
        "expected": "negative",
        "text": (
            "Shares plunged 18% after the automaker slashed full-year guidance and warned of "
            "widening operating losses across European plants."
        ),
    },
    {
        "lang": "en",
        "expected": "neutral",
        "text": (
            "The Federal Open Market Committee scheduled its two-day policy meeting for next "
            "Wednesday to review updated macroeconomic projections."
        ),
    },
]


def _softmax(logits: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs: np.ndarray[Any, Any] = np.asarray(
        exp_vals / np.sum(exp_vals, axis=-1, keepdims=True), dtype=np.float64
    )
    return probs


def compute_expected_calibration_error(
    probs: np.ndarray[Any, Any],
    y_true: np.ndarray[Any, Any],
    n_bins: int = 10,
) -> float:
    """Compute 10-bin Expected Calibration Error (ECE) over predicted probabilities."""
    confidences = np.max(probs, axis=-1)
    predictions = np.argmax(probs, axis=-1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = max(1, len(y_true))
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences <= hi)
        count = int(np.sum(in_bin))
        if count > 0:
            avg_conf = float(np.mean(confidences[in_bin]))
            avg_acc = float(np.mean(accuracies[in_bin]))
            ece += (count / n_total) * abs(avg_acc - avg_conf)
    return round(ece, 4)


def audit_split_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[int, int, int, float]:
    """Independently verify zero exact/alnum, article-group, and TF-IDF >= 0.75 leakage."""
    tr_fp = set(train_df["text"].astype(str).map(fingerprint_text))
    va_fp = set(val_df["text"].astype(str).map(fingerprint_text))
    te_fp = set(test_df["text"].astype(str).map(fingerprint_text))
    alnum_leak = len(tr_fp & te_fp) + len(va_fp & te_fp) + len(tr_fp & va_fp)

    shared_groups = 0
    if all("article_group_id" in d.columns for d in (train_df, val_df, test_df)):
        tr_g = set(train_df["article_group_id"].astype(str))
        va_g = set(val_df["article_group_id"].astype(str))
        te_g = set(test_df["article_group_id"].astype(str))
        shared_groups = len(tr_g & te_g) + len(va_g & te_g) + len(tr_g & va_g)

    near_dup_gte_75 = 0
    global_max_sim = 0.0
    train_val = pd.concat([train_df, val_df], ignore_index=True)
    for lg in ("vi", "en"):
        tv_sub = train_val[train_val["lang"] == lg]
        te_sub = test_df[test_df["lang"] == lg]
        if tv_sub.empty or te_sub.empty:
            continue
        vec = TfidfVectorizer(ngram_range=(1, 3), min_df=1)
        mat_tv = vec.fit_transform(tv_sub["text"].astype(str).map(canonical_similarity_text))
        mat_te = vec.transform(te_sub["text"].astype(str).map(canonical_similarity_text))
        max_sims = cosine_similarity(mat_te, mat_tv).max(axis=1)
        near_dup_gte_75 += int(np.sum(max_sims >= 0.75))
        global_max_sim = max(global_max_sim, float(np.max(max_sims)))

    return alnum_leak, shared_groups, near_dup_gte_75, round(global_max_sim, 4)


def _compute_split_metrics(
    y_true: np.ndarray[Any, Any],
    y_pred: np.ndarray[Any, Any],
) -> SplitMetrics:
    acc = float(accuracy_score(y_true, y_pred))
    macro = float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2]))
    weighted = float(f1_score(y_true, y_pred, average="weighted", labels=[0, 1, 2]))
    per_cls_arr = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2])
    per_cls = {ID_TO_LABEL[i]: round(float(per_cls_arr[i]), 4) for i in range(3)}
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    return SplitMetrics(
        sample_count=int(len(y_true)),
        accuracy=round(acc, 4),
        macro_f1=round(macro, 4),
        weighted_f1=round(weighted, 4),
        per_class_f1=per_cls,
        confusion_matrix=cm,
    )


def create_cpu_ort_session(onnx_path: Path, intra_op_threads: int) -> ort.InferenceSession:
    """Create optimized CPU ONNX Runtime session matching production deployment."""
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = intra_op_threads
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )


@torch.no_grad()
def _predict_pytorch_probs(
    checkpoint_dir: Path,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    max_length: int,
    temperature: float = 1.0,
    logit_bias: list[float] | None = None,
    batch_size: int = 32,
) -> np.ndarray[Any, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model: torch.nn.Module = AutoModelForSequenceClassification.from_pretrained(
        str(checkpoint_dir), local_files_only=True
    )
    model.train(False)
    model.to(device)

    bias_vals = logit_bias if logit_bias and len(logit_bias) == 3 else [0.0, 0.0, 0.0]
    bias_t = torch.tensor([bias_vals], dtype=torch.float32, device=device)
    probs_list: list[np.ndarray[Any, Any]] = []
    temp = max(0.1, float(temperature))
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        raw_logits = forward_pooled_logits(model, ids, mask).float()
        logits = ((raw_logits + bias_t) / temp).cpu().numpy()
        probs_list.append(_softmax(logits))

    return np.vstack(probs_list)


def _predict_onnx_probs(
    session: ort.InferenceSession,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    max_length: int,
    batch_size: int = 32,
) -> np.ndarray[Any, Any]:
    probs_list: list[np.ndarray[Any, Any]] = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
        ort_inputs = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        logits = np.asarray(session.run(["logits"], ort_inputs)[0])
        probs_list.append(_softmax(logits))
    return np.vstack(probs_list)


def benchmark_single_doc_cpu_latency(
    session: ort.InferenceSession,
    tokenizer: PreTrainedTokenizerBase,
    sample_texts: list[str],
    max_length: int,
    intra_op_threads: int,
) -> LatencyBenchmark:
    """Measure single-document CPU latency (tokenization + ONNX forward) across 100 docs."""
    docs = sample_texts[:100]
    for text in docs[:10]:
        enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="np")
        session.run(
            ["logits"],
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )

    timings_ms: list[float] = []
    for text in docs:
        t0 = time.perf_counter()
        enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="np")
        session.run(
            ["logits"],
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(timings_ms, dtype=np.float64)
    return LatencyBenchmark(
        num_docs=len(docs),
        intra_op_threads=intra_op_threads,
        mean_ms=round(float(np.mean(arr)), 2),
        p50_ms=round(float(np.percentile(arr, 50)), 2),
        p95_ms=round(float(np.percentile(arr, 95)), 2),
        p99_ms=round(float(np.percentile(arr, 99)), 2),
        min_ms=round(float(np.min(arr)), 2),
        max_ms=round(float(np.max(arr)), 2),
    )


def evaluate_and_benchmark_p21(
    *,
    checkpoint_dir: Path,
    onnx_fp32_path: Path,
    onnx_int8_path: Path,
    onnx_fp32_mb: float,
    onnx_int8_mb: float,
    train_parquet: Path,
    val_parquet: Path,
    test_parquet: Path,
    config: TrainingConfig,
    device_trained_on: str,
    training_duration_seconds: float,
    trainable_params_pct: float = 100.0,
) -> P21EvaluationReport:
    """Run full Gate 2 accuracy, forensic leakage, calibration, drift, and CPU latency checks."""
    train_df = pd.read_parquet(train_parquet)
    val_df = pd.read_parquet(val_parquet)
    test_df = pd.read_parquet(test_parquet)

    alnum_leak, grp_leak, near_dup_leak, max_tfidf_sim = audit_split_leakage(
        train_df, val_df, test_df
    )

    texts = test_df["text"].astype(str).tolist()
    y_true = test_df["label_id"].astype(int).to_numpy()
    langs = test_df["lang"].astype(str).to_numpy()

    temperature, logit_bias = load_checkpoint_calibration(checkpoint_dir)
    tokenizer = load_multilingual_tokenizer(str(checkpoint_dir))
    probs_pt = _predict_pytorch_probs(
        checkpoint_dir,
        tokenizer,
        texts,
        config.max_length,
        temperature=temperature,
        logit_bias=logit_bias,
    )
    preds_pt = np.argmax(probs_pt, axis=-1)

    sess_fp32 = create_cpu_ort_session(onnx_fp32_path, config.cpu_benchmark_threads)
    sess_int8 = create_cpu_ort_session(onnx_int8_path, config.cpu_benchmark_threads)
    sess_int8_2t = create_cpu_ort_session(onnx_int8_path, 2)

    probs_int8 = _predict_onnx_probs(sess_int8, tokenizer, texts, config.max_length)
    preds_int8 = np.argmax(probs_int8, axis=-1)

    ece_int8 = compute_expected_calibration_error(probs_int8, y_true, n_bins=10)
    pct_gt_999 = round(float(np.mean(np.max(probs_int8, axis=-1) > 0.999) * 100.0), 2)

    vi_mask = langs == "vi"
    en_mask = langs == "en"

    pt_vi = _compute_split_metrics(y_true[vi_mask], preds_pt[vi_mask])
    pt_en = _compute_split_metrics(y_true[en_mask], preds_pt[en_mask])
    pt_all = _compute_split_metrics(y_true, preds_pt)

    int8_vi = _compute_split_metrics(y_true[vi_mask], preds_int8[vi_mask])
    int8_en = _compute_split_metrics(y_true[en_mask], preds_int8[en_mask])
    int8_all = _compute_split_metrics(y_true, preds_int8)

    f1_drop_vi_pct = round(max(0.0, (pt_vi.macro_f1 - int8_vi.macro_f1) * 100.0), 3)
    f1_drop_en_pct = round(max(0.0, (pt_en.macro_f1 - int8_en.macro_f1) * 100.0), 3)
    f1_drop_all_pct = round(max(0.0, (pt_all.macro_f1 - int8_all.macro_f1) * 100.0), 3)
    mean_abs_prob_diff = round(float(np.mean(np.abs(probs_pt - probs_int8))), 5)
    size_reduction_pct = round((1.0 - (onnx_int8_mb / max(0.01, onnx_fp32_mb))) * 100.0, 2)

    news_len_texts = [t for t in texts if 100 <= len(t) <= 500]
    if len(news_len_texts) < 100:
        news_len_texts = texts[:100]

    lat_fp32 = benchmark_single_doc_cpu_latency(
        sess_fp32, tokenizer, news_len_texts, config.max_length, config.cpu_benchmark_threads
    )
    lat_int8 = benchmark_single_doc_cpu_latency(
        sess_int8, tokenizer, news_len_texts, config.max_length, config.cpu_benchmark_threads
    )
    lat_int8_2t = benchmark_single_doc_cpu_latency(
        sess_int8_2t, tokenizer, news_len_texts, config.max_length, 2
    )

    probe_texts = [p["text"] for p in QUALITATIVE_NEWS_PROBES]
    probe_probs = _predict_onnx_probs(sess_int8, tokenizer, probe_texts, config.max_length)
    qualitative_results: list[dict[str, Any]] = []
    qualitative_matches = 0
    for item, prob_row in zip(QUALITATIVE_NEWS_PROBES, probe_probs, strict=True):
        pred_idx = int(np.argmax(prob_row))
        pred_lbl = ID_TO_LABEL[pred_idx]
        matched = pred_lbl == item["expected"]
        if matched:
            qualitative_matches += 1
        qualitative_results.append(
            {
                "lang": item["lang"],
                "expected": item["expected"],
                "predicted": pred_lbl,
                "confidence": round(float(prob_row[pred_idx]), 4),
                "matched": matched,
                "text": item["text"],
            }
        )

    gate_checks = {
        "holdout_500_vi_500_en": int8_vi.sample_count >= 500 and int8_en.sample_count >= 500,
        "zero_exact_and_alnum_leakage": alnum_leak == 0,
        "zero_article_group_leakage": grp_leak == 0,
        "zero_near_duplicate_leakage_lt_0_75": near_dup_leak == 0 and max_tfidf_sim < 0.75,
        "vi_macro_f1_gte_0_84": int8_vi.macro_f1 >= 0.84,
        "en_macro_f1_gte_0_86": int8_en.macro_f1 >= 0.86,
        "int8_f1_drop_lte_1_2_pct": max(f1_drop_vi_pct, f1_drop_en_pct, f1_drop_all_pct) <= 1.2,
        "int8_size_reduction_gte_55_pct": size_reduction_pct >= 55.0,
        "mean_abs_prob_diff_lt_0_02": mean_abs_prob_diff < 0.02,
        "cpu_p95_latency_lte_45_ms": lat_int8.p95_ms <= 45.0,
        "probability_calibration_ece_lt_0_08": ece_int8 < 0.08 and pct_gt_999 < 25.0,
        "qualitative_probes_all_correct": qualitative_matches == len(QUALITATIVE_NEWS_PROBES),
    }

    return P21EvaluationReport(
        backbone_model=config.backbone_model,
        device_trained_on=device_trained_on,
        training_duration_seconds=training_duration_seconds,
        trainable_params_pct=trainable_params_pct,
        calibration_temperature=temperature,
        train_samples_vi=int((train_df["lang"] == "vi").sum()),
        train_samples_en=int((train_df["lang"] == "en").sum()),
        val_samples=int(len(val_df)),
        test_samples_vi=int8_vi.sample_count,
        test_samples_en=int8_en.sample_count,
        alnum_leakage_count=alnum_leak,
        shared_article_groups_count=grp_leak,
        near_dup_leakage_count_gte_0_75=near_dup_leak,
        max_train_test_tfidf_sim=max_tfidf_sim,
        ece_int8=ece_int8,
        pct_conf_gt_0_999=pct_gt_999,
        pytorch_vi=pt_vi,
        pytorch_en=pt_en,
        pytorch_overall=pt_all,
        onnx_int8_vi=int8_vi,
        onnx_int8_en=int8_en,
        onnx_int8_overall=int8_all,
        f1_drop_vi_pct=f1_drop_vi_pct,
        f1_drop_en_pct=f1_drop_en_pct,
        f1_drop_overall_pct=f1_drop_all_pct,
        mean_abs_prob_diff=mean_abs_prob_diff,
        onnx_fp32_size_mb=onnx_fp32_mb,
        onnx_int8_size_mb=onnx_int8_mb,
        size_reduction_pct=size_reduction_pct,
        cpu_latency_fp32=lat_fp32,
        cpu_latency_int8=lat_int8,
        cpu_latency_int8_2threads=lat_int8_2t,
        qualitative_predictions=qualitative_results,
        gate_checks=gate_checks,
        all_gates_passed=all(gate_checks.values()),
    )
