"""Spec 10 7-gate metrics, Temperature Scaling, ECE, and OOF threshold calibration."""

from __future__ import annotations

import math

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.metrics import f1_score
from torch import nn

from src.retention_schemas import (
    RETENTION_ID_TO_LABEL,
    RetentionEvalMetrics,
    RetentionRateBlock,
)

_Z_95 = 1.959963984540054
_TIER_DAYS: dict[int, int] = {0: 7, 1: 14, 2: 30}


def wilson_ci_95(hits: int, total: int) -> list[float] | None:
    if total <= 0:
        return None
    p = hits / total
    z2 = _Z_95 * _Z_95
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = _Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _rate(hits: int, total: int) -> RetentionRateBlock:
    return RetentionRateBlock(
        num=hits,
        den=total,
        val=round(hits / total, 4) if total > 0 else None,
        ci95=wilson_ci_95(hits, total),
    )


def softmax_np(logits: NDArray[np.float32]) -> NDArray[np.float32]:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float32)


def compute_ece(probs: NDArray[np.float32], y_true: NDArray[np.int64], n_bins: int = 10) -> float:
    conf = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    correct = (preds == y_true).astype(np.float32)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        mask = (conf > lo) & (conf <= hi) if lo > 0.0 else (conf >= lo) & (conf <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return round(float(ece), 4)


def predict_tiers_from_probs(
    probs: NDArray[np.float32],
    *,
    p_keep_threshold: float,
    p_high_value_threshold: float,
) -> NDArray[np.int64]:
    """Deterministically decode 3-class probabilities into ordinal tiers (0/1/2)."""
    p_hv = probs[:, 2]
    p_keep = probs[:, 1] + probs[:, 2]
    preds = np.zeros(len(probs), dtype=np.int64)
    preds[p_keep >= p_keep_threshold] = 1
    preds[p_hv >= p_high_value_threshold] = 2
    return preds


def fit_temperature_on_oof(
    oof_logits: NDArray[np.float32],
    y_true: NDArray[np.int64],
) -> float:
    """Fit scalar temperature T* minimizing NLL on out-of-fold logits."""
    logits_t = torch.from_numpy(oof_logits.astype(np.float32))
    labels_t = torch.from_numpy(y_true.astype(np.int64))
    nll_fn = nn.CrossEntropyLoss()
    best_t = 1.0
    best_nll = float("inf")
    for cand in np.linspace(0.50, 3.00, 251):
        loss = float(nll_fn(logits_t / float(cand), labels_t).item())
        if loss < best_nll:
            best_nll = loss
            best_t = float(cand)
    return round(best_t, 4)


def compute_retention_metrics(
    *,
    y_true: NDArray[np.int64],
    y_pred: NDArray[np.int64],
    probs: NDArray[np.float32],
    langs: list[str],
    categories: list[str],
    is_single_source: list[bool],
) -> RetentionEvalMetrics:
    """Compute exact Spec 10 7-gate metrics, Wilson 95% CIs, F1, ECE, and confusion matrix."""
    n = len(y_true)
    lang_arr = np.array(langs)
    cat_arr = np.array(categories)
    ss_arr = np.array(is_single_source, dtype=bool)

    exp_ext = y_true >= 1
    pred_ext = y_pred >= 1
    tp_ext = int(np.sum(exp_ext & pred_ext))
    exp_ext_n = int(np.sum(exp_ext))
    pred_ext_n = int(np.sum(pred_ext))

    exp_hv = y_true == 2
    tp_hv = int(np.sum(exp_hv & (y_pred == 2)))
    exp_hv_n = int(np.sum(exp_hv))

    dup_mask = cat_arr == "duplicate"
    dup_false = int(np.sum(dup_mask & pred_ext))
    dup_n = int(np.sum(dup_mask))

    ss_ext = ss_arr & exp_ext
    ss_ext_hits = int(np.sum(ss_ext & pred_ext))
    ss_ext_n = int(np.sum(ss_ext))

    ss_vi = ss_ext & (lang_arr == "vi")
    ss_en = ss_ext & (lang_arr == "en")
    ss_vi_hits = int(np.sum(ss_vi & pred_ext))
    ss_en_hits = int(np.sum(ss_en & pred_ext))

    ss_hv = ss_arr & exp_hv
    ss_hv_hits = int(np.sum(ss_hv & (y_pred == 2)))
    ss_hv_n = int(np.sum(ss_hv))

    ss_routine = ss_arr & (y_true == 0) & (cat_arr != "duplicate")
    ss_routine_fp = int(np.sum(ss_routine & pred_ext))
    ss_routine_n = int(np.sum(ss_routine))

    r_gt7 = _rate(tp_ext, exp_ext_n)
    p_gt7 = _rate(tp_ext, pred_ext_n)
    r_30d = _rate(tp_hv, exp_hv_n)
    dup_fp = _rate(dup_false, dup_n)
    ss_r = _rate(ss_ext_hits, ss_ext_n)
    ss_r_vi = _rate(ss_vi_hits, int(np.sum(ss_vi)))
    ss_r_en = _rate(ss_en_hits, int(np.sum(ss_en)))
    ss_30 = _rate(ss_hv_hits, ss_hv_n)
    ss_fpr = _rate(ss_routine_fp, ss_routine_n)

    gates: dict[str, bool] = {
        "recall_gt_7d": r_gt7.val is not None and r_gt7.val >= 0.90,
        "precision_gt_7d": p_gt7.val is not None and p_gt7.val >= 0.80,
        "recall_30d": r_30d.val is not None and r_30d.val >= 0.95,
        "duplicate_false_keep": dup_fp.val is not None and dup_fp.val <= 0.10,
        "single_source_recall": ss_r.val is not None and ss_r.val >= 0.90,
        "single_source_30d_recall": ss_30.val is not None and ss_hv_hits == ss_hv_n,
        "single_source_routine_fpr": ss_fpr.val is not None and ss_fpr.val <= 0.10,
    }

    cm: dict[str, dict[str, int]] = {
        RETENTION_ID_TO_LABEL[t]: {RETENTION_ID_TO_LABEL[p]: 0 for p in (0, 1, 2)}
        for t in (0, 1, 2)
    }
    for yt, yp in zip(y_true.tolist(), y_pred.tolist(), strict=True):
        cm[RETENTION_ID_TO_LABEL[int(yt)]][RETENTION_ID_TO_LABEL[int(yp)]] += 1

    vi_mask = lang_arr == "vi"
    en_mask = lang_arr == "en"
    f1_all = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_vi = (
        float(f1_score(y_true[vi_mask], y_pred[vi_mask], average="macro", zero_division=0))
        if bool(np.any(vi_mask))
        else 0.0
    )
    f1_en = (
        float(f1_score(y_true[en_mask], y_pred[en_mask], average="macro", zero_division=0))
        if bool(np.any(en_mask))
        else 0.0
    )
    extra_days = sum(_TIER_DAYS[int(p)] - 7 for p in y_pred.tolist())
    avg_days = (7 * n + extra_days) / n if n > 0 else 7.0

    return RetentionEvalMetrics(
        count=n,
        strict_gates_passed=sum(gates.values()),
        gates=gates,
        recall_gt_7d=r_gt7,
        precision_gt_7d=p_gt7,
        recall_30d=r_30d,
        duplicate_false_keep_rate=dup_fp,
        single_source_recall=ss_r,
        single_source_recall_vi=ss_r_vi,
        single_source_recall_en=ss_r_en,
        single_source_30d_recall=ss_30,
        single_source_routine_fpr=ss_fpr,
        catastrophic_hv_to_std=cm["high_value"]["standard"],
        false_std_to_hv=cm["standard"]["high_value"],
        exact_accuracy=round(float(np.mean(y_true == y_pred)), 4) if n > 0 else 0.0,
        macro_f1=round(f1_all, 4),
        macro_f1_vi=round(f1_vi, 4),
        macro_f1_en=round(f1_en, 4),
        ece=compute_ece(probs, y_true),
        extra_retention_days=extra_days,
        avg_retention_days=round(avg_days, 2),
        confusion_matrix=cm,
    )


def calibrate_thresholds_on_oof(
    *,
    oof_logits: NDArray[np.float32],
    y_true: NDArray[np.int64],
    langs: list[str],
    categories: list[str],
    is_single_source: list[bool],
) -> tuple[float, float, float, RetentionEvalMetrics]:
    """Fit Temperature T* + optimal (p_keep, p_high_value) STRICTLY on 5-Fold OOF logits."""
    temp = fit_temperature_on_oof(oof_logits, y_true)
    probs = softmax_np((oof_logits / temp).astype(np.float32))

    best_score = -1e9
    best_pair = (0.50, 0.50)
    best_metrics = compute_retention_metrics(
        y_true=y_true,
        y_pred=predict_tiers_from_probs(probs, p_keep_threshold=0.50, p_high_value_threshold=0.50),
        probs=probs,
        langs=langs,
        categories=categories,
        is_single_source=is_single_source,
    )

    for p_keep in np.linspace(0.32, 0.72, 21):
        for p_hv in np.linspace(0.25, 0.70, 19):
            preds = predict_tiers_from_probs(
                probs,
                p_keep_threshold=float(p_keep),
                p_high_value_threshold=float(p_hv),
            )
            m = compute_retention_metrics(
                y_true=y_true,
                y_pred=preds,
                probs=probs,
                langs=langs,
                categories=categories,
                is_single_source=is_single_source,
            )
            # Composite OOF objective balancing Spec 10 gates, precision/recall, F1, and 30d safety
            r7 = m.recall_gt_7d.val or 0.0
            p7 = m.precision_gt_7d.val or 0.0
            r30 = m.recall_30d.val or 0.0
            ssr = m.single_source_recall.val or 0.0
            fpr = m.single_source_routine_fpr.val or 0.0
            dfp = m.duplicate_false_keep_rate.val or 0.0
            soft_gates = (
                int(r7 >= 0.88)
                + int(p7 >= 0.80)
                + int(r30 >= 0.85)
                + int(ssr >= 0.85)
                + int(fpr <= 0.15)
                + int(dfp <= 0.15)
            )
            obj = (
                1.5 * m.strict_gates_passed
                + 1.0 * soft_gates
                + 2.5 * m.macro_f1
                + 1.0 * min(r7, 0.94)
                + 1.2 * min(p7, 0.88)
                + 0.8 * min(r30, 0.95)
                - 1.0 * max(0.0, fpr - 0.10)
                - 0.8 * max(0.0, dfp - 0.10)
                - 0.15 * m.catastrophic_hv_to_std
                - 0.10 * m.false_std_to_hv
            )
            if obj > best_score:
                best_score = obj
                best_pair = (round(float(p_keep), 4), round(float(p_hv), 4))
                best_metrics = m

    return temp, best_pair[0], best_pair[1], best_metrics
