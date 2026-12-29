"""Candidate 1: BGE-M3 1024-d + 28 causal/structural features Residual MLP ONNX classifier (<2MB).

Trains 5-Fold StratifiedGroupKFold models with Ordinal-Aware Class-Balanced Loss, calibrates
Temperature T* & decision thresholds strictly on OOF logits, and exports a single self-contained
5-fold averaged ONNX bundle with baked-in Z-score normalization and temperature scaling.
"""

from __future__ import annotations

import hashlib
import inspect
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.retention_calibrator import calibrate_thresholds_on_oof, softmax_np
from src.retention_features import FEATURE_SCHEMA_VERSION, NUM_RETENTION_FEATURES
from src.retention_schemas import (
    RetentionCalibrationConfig,
    RetentionCandidateReport,
    RetentionTrainingConfig,
)


class OrdinalClassBalancedLoss(nn.Module):
    """Class-balanced Cross-Entropy + explicit penalty on far ordinal errors (0 <-> 2)."""

    def __init__(
        self,
        class_weights: torch.Tensor,
        far_penalty: float = 2.2,
        label_smoothing: float = 0.04,
    ) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights.float())
        self.far_penalty = float(far_penalty)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        w: torch.Tensor = self.class_weights  # type: ignore[assignment]
        ce = F.cross_entropy(
            logits,
            targets,
            weight=w.to(device=logits.device, dtype=logits.dtype),
            label_smoothing=self.label_smoothing,
        )
        probs = F.softmax(logits, dim=-1)
        # Penalize probability mass placed 2 tiers away (standard<->high_value)
        is_std = (targets == 0).to(dtype=logits.dtype)
        is_hv = (targets == 2).to(dtype=logits.dtype)
        far_prob = is_std * probs[:, 2] + is_hv * probs[:, 0]
        ord_term = (self.far_penalty - 1.0) * torch.mean(-torch.log((1.0 - far_prob).clamp(1e-5)))
        return ce + 0.35 * ord_term


class BgeHybridRetentionNet(nn.Module):
    """Regularized Wide & Deep fusion over 1024-d BGE-M3 embedding + 28 tabular features."""

    def __init__(
        self,
        emb_dim: int = 1024,
        feat_dim: int = NUM_RETENTION_FEATURES,
        hidden_dim: int = 64,
        feat_hidden_dim: int = 32,
        dropout: float = 0.45,
    ) -> None:
        super().__init__()
        # Wide regularized linear residual path (strong inductive bias for small N < D)
        self.wide_emb_drop = nn.Dropout(min(0.60, dropout + 0.10))
        self.wide_feat_drop = nn.Dropout(min(0.35, dropout * 0.6))
        self.wide_head = nn.Linear(emb_dim + feat_dim, 3)

        # Compact non-linear interaction path
        self.emb_proj = nn.Sequential(
            nn.LayerNorm(emb_dim),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.feat_proj = nn.Sequential(
            nn.Linear(feat_dim, feat_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(feat_hidden_dim),
            nn.Dropout(min(0.30, dropout)),
        )
        fused = hidden_dim + feat_hidden_dim
        self.fuse = nn.Sequential(
            nn.Linear(fused, 48),
            nn.LayerNorm(48),
            nn.GELU(),
        )
        self.dropouts = nn.ModuleList([nn.Dropout(min(0.45, dropout)) for _ in range(5)])
        self.deep_head = nn.Linear(48, 3)

    def forward(self, embedding: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        wide_in = torch.cat([self.wide_emb_drop(embedding), self.wide_feat_drop(features)], dim=-1)
        wide_logits: torch.Tensor = self.wide_head(wide_in)
        h_e = self.emb_proj(embedding)
        h_f = self.feat_proj(features)
        h = self.fuse(torch.cat([h_e, h_f], dim=-1))
        if self.training:
            deep_out: torch.Tensor = torch.stack(
                [self.deep_head(dp(h)) for dp in self.dropouts], dim=0
            ).mean(dim=0)
            return 0.65 * wide_logits + 0.35 * deep_out
        deep_logits: torch.Tensor = self.deep_head(h)
        return 0.65 * wide_logits + 0.35 * deep_logits


class BgeHybridEnsembleOnnxWrapper(nn.Module):
    """Self-contained ONNX wrapper averaging K fold models with per-fold Z-score + Temperature."""

    def __init__(
        self,
        models: list[BgeHybridRetentionNet],
        feat_means: list[NDArray[np.float32]],
        feat_stds: list[NDArray[np.float32]],
        temperature: float,
    ) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)
        self.temperature = float(max(0.1, temperature))
        means_t = torch.from_numpy(np.stack(feat_means, axis=0).astype(np.float32))
        stds_t = torch.from_numpy(np.stack(feat_stds, axis=0).astype(np.float32))
        self.register_buffer("feat_means", means_t)
        self.register_buffer("feat_stds", stds_t)

    def forward(
        self, embedding: torch.Tensor, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        means: torch.Tensor = self.feat_means  # type: ignore[assignment]
        stds: torch.Tensor = self.feat_stds  # type: ignore[assignment]
        # Re-normalize embedding defensively to unit L2 norm
        emb_unit = embedding / embedding.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        logits_acc: list[torch.Tensor] = []
        for idx, mdl in enumerate(self.models):
            f_norm = ((features - means[idx]) / stds[idx]).clamp(min=-6.0, max=6.0)
            logits_acc.append(mdl(emb_unit, f_norm))
        avg_logits = torch.stack(logits_acc, dim=0).mean(dim=0) / self.temperature
        probs = F.softmax(avg_logits, dim=-1)
        return avg_logits, probs


def _compute_class_weights(y: NDArray[np.int64]) -> torch.Tensor:
    counts = np.bincount(y, minlength=3).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    inv = np.sqrt(len(y) / (3.0 * counts))
    inv = inv / np.mean(inv)
    return torch.tensor(inv, dtype=torch.float32)


def _train_single_fold(
    *,
    emb_tr: NDArray[np.float32],
    feat_tr: NDArray[np.float32],
    y_tr: NDArray[np.int64],
    emb_va: NDArray[np.float32],
    feat_va: NDArray[np.float32],
    y_va: NDArray[np.int64],
    config: RetentionTrainingConfig,
    seed: int,
    device: torch.device,
) -> tuple[BgeHybridRetentionNet, NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    mean = feat_tr.mean(axis=0).astype(np.float32)
    std = np.where(feat_tr.std(axis=0) > 1e-5, feat_tr.std(axis=0), 1.0).astype(np.float32)
    f_tr_n = np.clip((feat_tr - mean) / std, -6.0, 6.0).astype(np.float32)
    f_va_n = np.clip((feat_va - mean) / std, -6.0, 6.0).astype(np.float32)

    model = BgeHybridRetentionNet(
        emb_dim=emb_tr.shape[1],
        feat_dim=feat_tr.shape[1],
        hidden_dim=config.bge_hidden_dim,
        feat_hidden_dim=config.bge_feat_hidden_dim,
        dropout=config.bge_dropout,
    ).to(device)
    criterion = OrdinalClassBalancedLoss(
        _compute_class_weights(y_tr),
        far_penalty=config.ordinal_far_penalty,
    ).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=config.bge_lr,
        weight_decay=config.bge_weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config.bge_epochs)

    ds = TensorDataset(
        torch.from_numpy(emb_tr),
        torch.from_numpy(f_tr_n),
        torch.from_numpy(y_tr),
    )
    loader = DataLoader(ds, batch_size=config.bge_batch_size, shuffle=True)

    va_e_t = torch.from_numpy(emb_va).to(device)
    va_f_t = torch.from_numpy(f_va_n).to(device)

    best_score = -1.0
    best_state: dict[str, torch.Tensor] = {}
    best_val_logits = np.zeros((len(y_va), 3), dtype=np.float32)

    for _epoch in range(config.bge_epochs):
        model.train(True)
        for bx_e, bx_f, by in loader:
            bx_e = bx_e.to(device)
            bx_f = bx_f.to(device)
            by = by.to(device)
            # Small Gaussian embedding noise regularization for small-N robustness
            bx_e = bx_e + 0.015 * torch.randn_like(bx_e)
            bx_e = bx_e / bx_e.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(bx_e, bx_f), by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.train(False)
        with torch.no_grad():
            va_logits = model(va_e_t, va_f_t).cpu().numpy().astype(np.float32)
        va_preds = np.argmax(va_logits, axis=-1)
        f1 = float(f1_score(y_va, va_preds, average="macro", zero_division=0))
        far_err = int(np.sum((y_va == 2) & (va_preds == 0))) + int(
            np.sum((y_va == 0) & (va_preds == 2))
        )
        val_score = f1 - 0.015 * far_err
        if val_score > best_score:
            best_score = val_score
            best_val_logits = va_logits.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.cpu()
    model.load_state_dict(best_state)
    model.train(False)
    return model, mean, std, best_val_logits


def train_and_export_bge_hybrid_cv(
    *,
    train_df: pd.DataFrame,
    config: RetentionTrainingConfig,
    export_dir: Path,
) -> tuple[RetentionCandidateReport, RetentionCalibrationConfig, NDArray[np.float32]]:
    """Train 5-Fold BGE-M3 Hybrid MLP, calibrate strictly on OOF, and export ONNX (< 2 MB)."""
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    embs = np.stack(train_df["embedding"].tolist(), axis=0).astype(np.float32)
    feats = np.stack(train_df["features"].tolist(), axis=0).astype(np.float32)
    y_all = train_df["label_id"].to_numpy(dtype=np.int64)
    folds = train_df["fold"].to_numpy(dtype=np.int64)
    langs = train_df["lang"].astype(str).tolist()
    categories = train_df["category"].astype(str).tolist()
    is_ss = train_df["is_single_source"].astype(bool).tolist()

    oof_logits = np.zeros((len(train_df), 3), dtype=np.float32)
    fold_models: list[BgeHybridRetentionNet] = []
    fold_means: list[NDArray[np.float32]] = []
    fold_stds: list[NDArray[np.float32]] = []

    n_folds = int(folds.max()) + 1
    for fold in range(n_folds):
        tr_m = folds != fold
        va_m = folds == fold
        mdl, mean, std, va_logits = _train_single_fold(
            emb_tr=embs[tr_m],
            feat_tr=feats[tr_m],
            y_tr=y_all[tr_m],
            emb_va=embs[va_m],
            feat_va=feats[va_m],
            y_va=y_all[va_m],
            config=config,
            seed=config.seed + fold * 17,
            device=device,
        )
        oof_logits[va_m] = va_logits
        fold_models.append(mdl)
        fold_means.append(mean)
        fold_stds.append(std)

    temp, p_keep, p_hv, oof_metrics = calibrate_thresholds_on_oof(
        oof_logits=oof_logits,
        y_true=y_all,
        langs=langs,
        categories=categories,
        is_single_source=is_ss,
    )

    # Export self-contained 5-fold averaged ONNX bundle
    export_dir.mkdir(parents=True, exist_ok=True)
    wrapper = BgeHybridEnsembleOnnxWrapper(
        models=fold_models,
        feat_means=fold_means,
        feat_stds=fold_stds,
        temperature=temp,
    )
    wrapper.train(False)
    wrapper.cpu()

    onnx_filename = "model.onnx"
    onnx_path = export_dir / onnx_filename
    dummy_e = torch.randn(2, embs.shape[1], dtype=torch.float32)
    dummy_f = torch.randn(2, feats.shape[1], dtype=torch.float32)
    export_kwargs: dict[str, Any] = {
        "opset_version": config.onnx_opset,
        "input_names": ["embedding", "features"],
        "output_names": ["logits", "probs"],
        "dynamic_axes": {
            "embedding": {0: "batch_size"},
            "features": {0: "batch_size"},
            "logits": {0: "batch_size"},
            "probs": {0: "batch_size"},
        },
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(wrapper, (dummy_e, dummy_f), str(onnx_path), **export_kwargs)

    onnx_m = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_m)

    # Verify numerical parity & benchmark CPU latency
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    with torch.no_grad():
        pt_logits, pt_probs = wrapper(torch.from_numpy(embs[:16]), torch.from_numpy(feats[:16]))
    ort_out = sess.run(["logits", "probs"], {"embedding": embs[:16], "features": feats[:16]})
    max_diff = float(np.max(np.abs(pt_probs.numpy() - ort_out[1])))
    if max_diff > 1e-4:
        raise RuntimeError(f"ONNX parity mismatch for BGE hybrid head: max_diff={max_diff}")

    lat_ms: list[float] = []
    for i in range(min(60, len(embs))):
        s_t = time.perf_counter()
        sess.run(["probs"], {"embedding": embs[i : i + 1], "features": feats[i : i + 1]})
        lat_ms.append((time.perf_counter() - s_t) * 1000.0)

    onnx_sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 3)

    cal_cfg = RetentionCalibrationConfig(
        policy_version="v4-onnx-01",
        model_kind="bge_hybrid_mlp",
        backbone_name="BAAI/bge-m3+28f-hybrid-5fold",
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        num_features=NUM_RETENTION_FEATURES,
        max_length=512,
        temperature=temp,
        p_keep_threshold=p_keep,
        p_high_value_threshold=p_hv,
        onnx_filename=onnx_filename,
        onnx_sha256=onnx_sha,
        oof_macro_f1=oof_metrics.macro_f1,
        oof_strict_gates=oof_metrics.strict_gates_passed,
    )
    (export_dir / "retention_calibration.json").write_text(
        cal_cfg.model_dump_json(indent=2), encoding="utf-8"
    )

    elapsed = round(time.perf_counter() - t0, 2)
    report = RetentionCandidateReport(
        candidate_name="bge_m3_hybrid_head",
        model_kind="bge_hybrid_mlp",
        backbone_name="BAAI/bge-m3+28f-hybrid-5fold",
        device_used=device_name,
        train_seconds=elapsed,
        temperature=temp,
        p_keep_threshold=p_keep,
        p_high_value_threshold=p_hv,
        oof_metrics=oof_metrics,
        onnx_size_mb=size_mb,
        cpu_p50_ms=round(float(np.percentile(lat_ms, 50)), 3) if lat_ms else 0.0,
        cpu_p95_ms=round(float(np.percentile(lat_ms, 95)), 3) if lat_ms else 0.0,
        fp32_to_int8_max_f1_drop_pct=0.0,
    )
    return report, cal_cfg, softmax_np((oof_logits / temp).astype(np.float32))
