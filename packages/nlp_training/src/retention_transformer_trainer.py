"""Candidates 2 & 3: Fine-tuned XLM-RoBERTa-base & mDeBERTa-v3-base ONNX QInt8 for retention.

Optimized for small-N (N=335..469) & 4 GB VRAM (RTX 3050):
- Freezes embeddings + bottom encoder layers to prevent small-N overfitting.
- Uses Hybrid 0.5*CLS + 0.5*MaskedMean pooling, 5x Multi-Sample Dropout, Ordinal-Aware
  Class-Balanced Loss, fp16 mixed precision, and gradient checkpointing.
- Runs full 5-Fold StratifiedGroupKFold CV for honest OOF logits & threshold calibration,
  then exports Outlier-Aware Dynamic QInt8 ONNX with FP32-vs-INT8 parity verification.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from numpy.typing import NDArray
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import f1_score
from torch import nn
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModel,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    get_cosine_schedule_with_warmup,
)

from src.onnx_exporter import directory_model_size_mb
from src.retention_bge_head import OrdinalClassBalancedLoss, _compute_class_weights
from src.retention_calibrator import calibrate_thresholds_on_oof, softmax_np
from src.retention_features import FEATURE_SCHEMA_VERSION, NUM_RETENTION_FEATURES
from src.retention_schemas import (
    RetentionCalibrationConfig,
    RetentionCandidateReport,
    RetentionModelKind,
    RetentionTrainingConfig,
)
from src.trainer import load_multilingual_tokenizer, set_deterministic_seed


class _RetentionTextDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int,
    ) -> None:
        enc = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_token_type_ids=False,
        )
        self.input_ids: list[list[int]] = list(enc["input_ids"])
        self.attention_mask: list[list[int]] = list(enc["attention_mask"])
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


class RetentionPooledTransformer(nn.Module):
    """Encoder backbone (XLM-R or mDeBERTa-v3) + 0.5*CLS + 0.5*MaskedMean + Multi-Sample Dropout."""

    def __init__(self, encoder: PreTrainedModel, hidden_size: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.encoder = encoder
        self.norm = nn.LayerNorm(hidden_size)
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(5)])
        self.classifier = nn.Linear(hidden_size, 3)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = out.last_hidden_state
        cls_vec = seq[:, 0, :]
        mask_f = attention_mask.unsqueeze(-1).to(dtype=seq.dtype)
        mean_vec = (seq * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        pooled = self.norm(0.5 * cls_vec + 0.5 * mean_vec)
        if self.training:
            logits: torch.Tensor = torch.stack(
                [self.classifier(dp(pooled)) for dp in self.dropouts], dim=0
            ).mean(dim=0)
            return logits
        eval_logits: torch.Tensor = self.classifier(pooled)
        return eval_logits


class RetentionTransformerOnnxWrapper(nn.Module):
    """Export wrapper baking calibrated Temperature T* directly into ONNX logits."""

    def __init__(self, model: RetentionPooledTransformer, temperature: float) -> None:
        super().__init__()
        self.model = model
        self.temperature = float(max(0.1, temperature))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.model(input_ids, attention_mask) / self.temperature
        return out


def _load_encoder_offline_first(backbone_name: str) -> PreTrainedModel:
    for local_only in (True, False):
        try:
            enc: PreTrainedModel = AutoModel.from_pretrained(
                backbone_name,
                local_files_only=local_only,
            )
            return enc
        except Exception:
            if not local_only:
                raise
    raise RuntimeError(f"Failed to load backbone {backbone_name}")


def _freeze_bottom_layers(encoder: PreTrainedModel, n_freeze: int) -> None:
    emb = getattr(encoder, "embeddings", None)
    if emb is not None:
        for p in emb.parameters():
            p.requires_grad = False
    enc_mod = getattr(encoder, "encoder", None)
    layers = getattr(enc_mod, "layer", None)
    if layers is not None:
        for i, layer in enumerate(layers):
            if i < n_freeze:
                for p in layer.parameters():
                    p.requires_grad = False


def _collate_pad(
    batch: list[dict[str, Any]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.tensor([int(x["labels"]) for x in batch], dtype=torch.long)
    for i, item in enumerate(batch):
        ln = len(item["input_ids"])
        ids[i, :ln] = torch.tensor(item["input_ids"], dtype=torch.long)
        mask[i, :ln] = torch.tensor(item["attention_mask"], dtype=torch.long)
    return ids, mask, labels


def _train_one_transformer_fold(
    *,
    backbone_name: str,
    tokenizer: PreTrainedTokenizerBase,
    tr_texts: list[str],
    tr_labels: list[int],
    va_texts: list[str],
    va_labels: list[int],
    config: RetentionTrainingConfig,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], NDArray[np.float32], float]:
    set_deterministic_seed(seed)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    encoder = _load_encoder_offline_first(backbone_name)
    _freeze_bottom_layers(encoder, config.transformer_freeze_layers)
    if hasattr(encoder, "enable_input_require_grads"):
        encoder.enable_input_require_grads()  # type: ignore[no-untyped-call]
    if hasattr(encoder, "gradient_checkpointing_enable"):
        encoder.gradient_checkpointing_enable(  # type: ignore[no-untyped-call]
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    hidden_size = int(getattr(encoder.config, "hidden_size", 768))
    model = RetentionPooledTransformer(encoder, hidden_size=hidden_size).to(device)

    tr_ds = _RetentionTextDataset(tr_texts, tr_labels, tokenizer, config.transformer_max_length)
    va_ds = _RetentionTextDataset(va_texts, va_labels, tokenizer, config.transformer_max_length)
    tr_loader = DataLoader(
        tr_ds,
        batch_size=config.transformer_batch_size,
        shuffle=True,
        collate_fn=lambda b: _collate_pad(b, pad_id),
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=8,
        shuffle=False,
        collate_fn=lambda b: _collate_pad(b, pad_id),
    )

    enc_params = [p for n, p in model.named_parameters() if p.requires_grad and "encoder." in n]
    head_params = [
        p for n, p in model.named_parameters() if p.requires_grad and "encoder." not in n
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": config.transformer_lr},
            {"params": head_params, "lr": config.transformer_head_lr},
        ],
        weight_decay=config.transformer_weight_decay,
    )
    steps_per_epoch = max(
        1, (len(tr_loader) + config.transformer_grad_accum - 1) // config.transformer_grad_accum
    )
    total_steps = steps_per_epoch * config.transformer_epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.12 * total_steps)),
        num_training_steps=total_steps,
    )
    criterion = OrdinalClassBalancedLoss(
        _compute_class_weights(np.array(tr_labels, dtype=np.int64)),
        far_penalty=config.ordinal_far_penalty,
    ).to(device)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    use_amp = use_bf16 or use_fp16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = GradScaler("cuda", enabled=use_fp16)

    best_score = -1.0
    best_state: dict[str, torch.Tensor] = {}
    best_val_logits = np.zeros((len(va_labels), 3), dtype=np.float32)
    y_va_arr = np.array(va_labels, dtype=np.int64)

    for _epoch in range(config.transformer_epochs):
        model.train(True)
        optimizer.zero_grad(set_to_none=True)
        for step, (ids, mask, lbls) in enumerate(tr_loader, start=1):
            ids = ids.to(device)
            mask = mask.to(device)
            lbls = lbls.to(device)
            with autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(ids, mask)
                loss = criterion(logits, lbls) / float(config.transformer_grad_accum)
            if not bool(torch.isfinite(loss).item()):
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            if step % config.transformer_grad_accum == 0 or step == len(tr_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        model.train(False)
        chunks: list[NDArray[np.float32]] = []
        with torch.no_grad():
            for ids, mask, _ in va_loader:
                ids = ids.to(device)
                mask = mask.to(device)
                with autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out_l = model(ids, mask)
                chunks.append(out_l.float().cpu().numpy().astype(np.float32))
        va_logits = np.concatenate(chunks, axis=0)
        va_preds = np.argmax(va_logits, axis=-1)
        f1 = float(f1_score(y_va_arr, va_preds, average="macro", zero_division=0))
        far_err = int(np.sum((y_va_arr == 2) & (va_preds == 0))) + int(
            np.sum((y_va_arr == 0) & (va_preds == 2))
        )
        score = f1 - 0.015 * far_err
        if score > best_score:
            best_score = score
            best_val_logits = va_logits.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    del model, encoder, optimizer, scheduler, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_state, best_val_logits, best_score


def export_retention_transformer_onnx(
    *,
    backbone_name: str,
    state_dict: dict[str, torch.Tensor],
    tokenizer: PreTrainedTokenizerBase,
    temperature: float,
    export_dir: Path,
    opset: int = 17,
    sample_texts: list[str] | None = None,
    sample_labels: NDArray[np.int64] | None = None,
    max_length: int = 512,
) -> tuple[Path, float, float, float, float]:
    """Export calibrated transformer to Outlier-Aware ONNX QInt8 & verify FP32->INT8 parity."""
    export_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = export_dir / "_tmp_fp32"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    encoder = _load_encoder_offline_first(backbone_name)
    hidden_size = int(getattr(encoder.config, "hidden_size", 768))
    model = RetentionPooledTransformer(encoder, hidden_size=hidden_size)
    model.load_state_dict(state_dict)
    model.train(False)
    model.cpu()

    wrapper = RetentionTransformerOnnxWrapper(model, temperature=temperature)
    wrapper.train(False)

    dummy = tokenizer(
        "[LANG=vi] [CLUSTER=1] OmniNews AI kiểm chứng xuất ONNX QInt8.",
        return_tensors="pt",
        max_length=32,
        truncation=True,
    )
    dummy_ids = dummy["input_ids"].to(torch.long)
    dummy_mask = dummy["attention_mask"].to(torch.long)

    fp32_path = tmp_dir / "model.onnx"
    export_kwargs: dict[str, Any] = {
        "opset_version": opset,
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        },
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(wrapper, (dummy_ids, dummy_mask), str(fp32_path), **export_kwargs)

    onnx_m = onnx.load(str(fp32_path), load_external_data=True)
    onnx.checker.check_model(onnx_m)

    inits = {init.name for init in onnx_m.graph.initializer}
    excluded: list[str] = []
    for node in onnx_m.graph.node:
        nm = node.name or ""
        if node.op_type == "MatMul" and not (set(node.input) & inits):
            excluded.append(nm)
        elif node.op_type == "Gemm" or "classifier" in nm:
            excluded.append(nm)
        elif node.op_type == "MatMul" and "output/dense" in nm and "attention" not in nm:
            excluded.append(nm)

    step1 = tmp_dir / "_step1_gather.onnx"
    int8_path = export_dir / "model_int8.onnx"
    try:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(step1),
            op_types_to_quantize=["Gather"],
            per_channel=False,
            weight_type=QuantType.QInt8,
        )
        quantize_dynamic(
            model_input=str(step1),
            model_output=str(int8_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=excluded,
            per_channel=True,
            weight_type=QuantType.QInt8,
            extra_options={"MatMulConstBOnly": True},
        )
    finally:
        step1.unlink(missing_ok=True)

    tokenizer.save_pretrained(str(export_dir))

    # Parity & CPU latency check
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess_int8 = ort.InferenceSession(
        str(int8_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    lat_ms: list[float] = []
    f1_drop_pct = 0.0
    if sample_texts:
        fp32_preds: list[int] = []
        int8_preds: list[int] = []
        for txt in sample_texts[:40]:
            enc_np = tokenizer(txt, truncation=True, max_length=max_length, return_tensors="np")
            inp = {
                "input_ids": enc_np["input_ids"].astype(np.int64),
                "attention_mask": enc_np["attention_mask"].astype(np.int64),
            }
            with torch.no_grad():
                pt_l = wrapper(
                    torch.from_numpy(inp["input_ids"]), torch.from_numpy(inp["attention_mask"])
                ).numpy()
            t_s = time.perf_counter()
            ort_l = sess_int8.run(["logits"], inp)[0]
            lat_ms.append((time.perf_counter() - t_s) * 1000.0)
            fp32_preds.append(int(np.argmax(pt_l[0])))
            int8_preds.append(int(np.argmax(ort_l[0])))
        if sample_labels is not None and len(sample_labels) >= len(fp32_preds):
            y_sub = sample_labels[: len(fp32_preds)]
            f1_pt = float(f1_score(y_sub, fp32_preds, average="macro", zero_division=0))
            f1_q = float(f1_score(y_sub, int8_preds, average="macro", zero_division=0))
            f1_drop_pct = round(max(0.0, (f1_pt - f1_q) * 100.0), 3)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    size_mb = directory_model_size_mb(int8_path)
    p50 = round(float(np.percentile(lat_ms, 50)), 2) if lat_ms else 0.0
    p95 = round(float(np.percentile(lat_ms, 95)), 2) if lat_ms else 0.0
    return int8_path, size_mb, p50, p95, f1_drop_pct


def train_and_export_transformer_cv(
    *,
    train_df: pd.DataFrame,
    backbone_name: str,
    model_kind: RetentionModelKind,
    candidate_name: str,
    config: RetentionTrainingConfig,
    export_dir: Path,
) -> tuple[RetentionCandidateReport, RetentionCalibrationConfig, NDArray[np.float32]]:
    """Run 5-Fold StratifiedGroupKFold CV for XLM-R or mDeBERTa-v3 and export best ONNX QInt8."""
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    tokenizer = load_multilingual_tokenizer(backbone_name)

    texts = train_df["text"].astype(str).tolist()
    y_all = train_df["label_id"].to_numpy(dtype=np.int64)
    folds = train_df["fold"].to_numpy(dtype=np.int64)
    langs = train_df["lang"].astype(str).tolist()
    categories = train_df["category"].astype(str).tolist()
    is_ss = train_df["is_single_source"].astype(bool).tolist()

    oof_logits = np.zeros((len(train_df), 3), dtype=np.float32)
    best_fold_score = -1e9
    best_fold_state: dict[str, torch.Tensor] = {}

    n_folds = int(folds.max()) + 1
    for fold in range(n_folds):
        tr_idx = [i for i, f in enumerate(folds.tolist()) if f != fold]
        va_idx = [i for i, f in enumerate(folds.tolist()) if f == fold]
        state, va_logits, f_score = _train_one_transformer_fold(
            backbone_name=backbone_name,
            tokenizer=tokenizer,
            tr_texts=[texts[i] for i in tr_idx],
            tr_labels=[int(y_all[i]) for i in tr_idx],
            va_texts=[texts[i] for i in va_idx],
            va_labels=[int(y_all[i]) for i in va_idx],
            config=config,
            seed=config.seed + fold * 29,
            device=device,
        )
        for pos, orig_i in enumerate(va_idx):
            oof_logits[orig_i] = va_logits[pos]
        if f_score > best_fold_score:
            best_fold_score = f_score
            best_fold_state = state
        print(
            f"  [{candidate_name}] fold {fold + 1}/{n_folds} done | fold_score={f_score:.4f}",
            flush=True,
        )

    temp, p_keep, p_hv, oof_metrics = calibrate_thresholds_on_oof(
        oof_logits=oof_logits,
        y_true=y_all,
        langs=langs,
        categories=categories,
        is_single_source=is_ss,
    )

    int8_path, size_mb, p50_ms, p95_ms, f1_drop = export_retention_transformer_onnx(
        backbone_name=backbone_name,
        state_dict=best_fold_state,
        tokenizer=tokenizer,
        temperature=temp,
        export_dir=export_dir,
        opset=config.onnx_opset,
        sample_texts=texts[:40],
        sample_labels=y_all[:40],
        max_length=config.transformer_max_length,
    )
    onnx_sha = hashlib.sha256(int8_path.read_bytes()).hexdigest()

    cal_cfg = RetentionCalibrationConfig(
        policy_version="v4-onnx-01",
        model_kind=model_kind,
        backbone_name=backbone_name,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        num_features=NUM_RETENTION_FEATURES,
        max_length=config.transformer_max_length,
        temperature=temp,
        p_keep_threshold=p_keep,
        p_high_value_threshold=p_hv,
        onnx_filename="model_int8.onnx",
        onnx_sha256=onnx_sha,
        oof_macro_f1=oof_metrics.macro_f1,
        oof_strict_gates=oof_metrics.strict_gates_passed,
    )
    (export_dir / "retention_calibration.json").write_text(
        cal_cfg.model_dump_json(indent=2), encoding="utf-8"
    )

    elapsed = round(time.perf_counter() - t0, 2)
    report = RetentionCandidateReport(
        candidate_name=candidate_name,
        model_kind=model_kind,
        backbone_name=backbone_name,
        device_used=device_name,
        train_seconds=elapsed,
        temperature=temp,
        p_keep_threshold=p_keep,
        p_high_value_threshold=p_hv,
        oof_metrics=oof_metrics,
        onnx_size_mb=size_mb,
        cpu_p50_ms=p50_ms,
        cpu_p95_ms=p95_ms,
        fp32_to_int8_max_f1_drop_pct=f1_drop,
    )
    return report, cal_cfg, softmax_np((oof_logits / temp).astype(np.float32))
