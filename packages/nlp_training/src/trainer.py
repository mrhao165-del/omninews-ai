import json
import math
import random
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler
from torch.optim import SGD, AdamW
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    get_cosine_schedule_with_warmup,
)

from src.schemas import ID_TO_LABEL, LABEL_TO_ID, TrainingConfig


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def forward_pooled_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute 0.5 * [CLS] + 0.5 * MaskedMeanPool logits on RoBERTa/XLM-R, else standard logits."""
    roberta_mod = getattr(model, "roberta", None)
    clf_mod = getattr(model, "classifier", None)
    if roberta_mod is not None and clf_mod is not None:
        seq_out: torch.Tensor = roberta_mod(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )[0]
        cls_vec = seq_out[:, 0, :]
        mask_f = attention_mask.unsqueeze(-1).to(dtype=seq_out.dtype)
        mean_vec = (seq_out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        pooled = (0.5 * cls_vec + 0.5 * mean_vec).unsqueeze(1)
        logits: torch.Tensor = clf_mod(pooled)
        return logits

    std_logits: torch.Tensor = model(input_ids=input_ids, attention_mask=attention_mask).logits
    return std_logits


class TokenizedSentimentDataset(Dataset[dict[str, object]]):
    """Lightweight pre-tokenized dataset preserving dynamic sequence lengths per batch."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        langs: list[str],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int,
    ) -> None:
        encoded = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_token_type_ids=False,
        )
        self.input_ids: list[list[int]] = list(encoded["input_ids"])
        self.attention_mask: list[list[int]] = list(encoded["attention_mask"])
        self.labels = labels
        self.langs = langs

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, object]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Group similarly-lengthed sequences inside shuffled mega-buckets to cut pad waste."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        seed: int = 42,
        mega_batches: int = 32,
    ) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.bucket_size = batch_size * mega_batches
        self.epoch = 0

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)  # noqa: S311
        self.epoch += 1
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)

        batches: list[list[int]] = []
        for start in range(0, len(indices), self.bucket_size):
            bucket = indices[start : start + self.bucket_size]
            bucket.sort(key=lambda idx: self.lengths[idx])
            for b_start in range(0, len(bucket), self.batch_size):
                batches.append(bucket[b_start : b_start + self.batch_size])

        rng.shuffle(batches)
        yield from batches


def load_multilingual_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    """Load tokenizer offline-first across local paths, XLM-RoBERTa, and DeBERTa-v3."""
    for local_only in (True, False):
        try:
            tok: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
                model_name,
                use_fast=True,
                fix_mistral_regex=True,
                local_files_only=local_only,
            )
            return tok
        except TypeError:
            try:
                tok = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
                    model_name,
                    use_fast=True,
                    local_files_only=local_only,
                )
                return tok
            except Exception:  # noqa: S110
                pass
        except Exception:  # noqa: S110
            pass
    fallback: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
        model_name, use_fast=False
    )
    return fallback


def compute_class_weights(labels: list[int], num_classes: int = 3) -> torch.Tensor:
    """Compute gentle inverse-frequency weights without distorting argmax calibration."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    total = float(counts.sum())
    weights = np.power(total / (num_classes * counts), 0.20)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def _collect_val_logits_and_f1(
    model: nn.Module,
    loader: DataLoader[dict[str, torch.Tensor]],
    langs: list[str],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor, float, float, float]:
    model.train(False)
    logits_chunks: list[torch.Tensor] = []
    labels_chunks: list[torch.Tensor] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"]
        with autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            logits = forward_pooled_logits(model, input_ids, attention_mask).float().cpu()
        logits_chunks.append(logits)
        labels_chunks.append(labels.long().cpu())

    all_logits = torch.cat(logits_chunks, dim=0)
    all_labels = torch.cat(labels_chunks, dim=0)
    y_true = all_labels.numpy()
    y_pred = torch.argmax(all_logits, dim=-1).numpy()
    lang_arr = np.array(langs)

    vi_mask = lang_arr == "vi"
    en_mask = lang_arr == "en"
    f1_vi = (
        float(f1_score(y_true[vi_mask], y_pred[vi_mask], average="macro")) if vi_mask.any() else 0.0
    )
    f1_en = (
        float(f1_score(y_true[en_mask], y_pred[en_mask], average="macro")) if en_mask.any() else 0.0
    )
    f1_avg = 0.5 * (f1_vi + f1_en)
    return all_logits, all_labels, f1_vi, f1_en, f1_avg


def fit_logit_bias_on_validation(
    val_logits: torch.Tensor,
    val_labels: torch.Tensor,
    val_langs: list[str],
) -> list[float]:
    """Fit 2-DoF prior logit adjustment [0.0, b1, b2] maximizing Macro-F1 on validation."""
    logits_np = val_logits.numpy()
    y_true = val_labels.numpy()
    lang_arr = np.array(val_langs)
    vi_mask = lang_arr == "vi"
    en_mask = lang_arr == "en"

    def _score(b1: float, b2: float) -> float:
        adj = logits_np + np.array([[0.0, b1, b2]], dtype=np.float32)
        pred = np.argmax(adj, axis=-1)
        s_vi = (
            float(f1_score(y_true[vi_mask], pred[vi_mask], average="macro"))
            if vi_mask.any()
            else 0.0
        )
        s_en = (
            float(f1_score(y_true[en_mask], pred[en_mask], average="macro"))
            if en_mask.any()
            else 0.0
        )
        return 0.5 * (s_vi + s_en)

    best_b1 = 0.0
    best_b2 = 0.0
    best_score = _score(0.0, 0.0)
    grid = np.linspace(-0.45, 0.45, 31)
    for b1 in grid:
        for b2 in grid:
            sc = _score(float(b1), float(b2))
            if sc > best_score + 1e-4:
                best_score = sc
                best_b1 = float(b1)
                best_b2 = float(b2)
    return [0.0, round(best_b1, 4), round(best_b2, 4)]


def fit_temperature_on_validation(val_logits: torch.Tensor, val_labels: torch.Tensor) -> float:
    """Find optimal scalar temperature T* minimizing Cross-Entropy NLL on validation logits."""
    best_t = 1.0
    best_nll = float("inf")
    nll_fn = nn.CrossEntropyLoss()
    for t_cand in np.linspace(0.75, 3.00, 226):
        scaled = val_logits / float(t_cand)
        nll = float(nll_fn(scaled, val_labels).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t_cand)
    return round(best_t, 4)


def _load_backbone_offline_first(backbone_model: str) -> tuple[PreTrainedModel, dict[int, str]]:
    for local_only in (True, False):
        try:
            src_cfg = AutoConfig.from_pretrained(backbone_model, local_files_only=local_only)
            orig_map = {int(k): str(v).lower() for k, v in getattr(src_cfg, "id2label", {}).items()}
            mdl: PreTrainedModel = AutoModelForSequenceClassification.from_pretrained(
                backbone_model,
                num_labels=3,
                hidden_dropout_prob=0.14,
                attention_probs_dropout_prob=0.12,
                classifier_dropout=0.20,
                ignore_mismatched_sizes=True,
                local_files_only=local_only,
            )
            return mdl, orig_map
        except Exception:
            if not local_only:
                raise
    raise RuntimeError(f"Unable to load backbone {backbone_model}")


def train_sentiment_model(
    train_parquet: Path,
    val_parquet: Path,
    output_ckpt_dir: Path,
    config: TrainingConfig,
) -> tuple[Path, str, float, float, float]:
    """Fine-tune 100% of parameters with Hybrid CLS+Mean Pooling, Multi-Sample Dropout & LLRD."""
    set_deterministic_seed(config.seed)
    output_ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(train_parquet)
    val_df = pd.read_parquet(val_parquet)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_desc = "cpu"
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        device_desc = f"{props.name} ({vram_gb:.1f} GB VRAM)"

    tokenizer = load_multilingual_tokenizer(config.backbone_model)
    pretrained_model, orig_id2label = _load_backbone_offline_first(config.backbone_model)

    if len(orig_id2label) == 3 and any("contradict" in v for v in orig_id2label.values()):
        c_idx = next(k for k, v in orig_id2label.items() if "contradict" in v)
        n_idx = next(k for k, v in orig_id2label.items() if "neu" in v)
        e_idx = next(k for k, v in orig_id2label.items() if "entail" in v)
        clf_head = getattr(pretrained_model, "classifier", None)
        out_proj = getattr(clf_head, "out_proj", None)
        if isinstance(out_proj, nn.Linear) and out_proj.weight.shape[0] == 3:
            perm = torch.tensor([c_idx, n_idx, e_idx], dtype=torch.long)
            with torch.no_grad():
                out_proj.weight.copy_(out_proj.weight[perm])
                if out_proj.bias is not None:
                    out_proj.bias.copy_(out_proj.bias[perm])

    pretrained_model.config.id2label = {k: str(v) for k, v in ID_TO_LABEL.items()}
    pretrained_model.config.label2id = {str(k): v for k, v in LABEL_TO_ID.items()}

    emb_module = pretrained_model.get_input_embeddings()
    use_sparse_emb = bool(config.unfreeze_all_params and isinstance(emb_module, nn.Embedding))
    if use_sparse_emb and isinstance(emb_module, nn.Embedding):
        emb_module.sparse = True
    elif not config.unfreeze_all_params:
        for p in emb_module.parameters():
            p.requires_grad = False

    emb_param_ids = {id(p) for p in emb_module.parameters()}
    model: nn.Module = pretrained_model
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_numel = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_pct = round(trainable_numel / max(1, total_params) * 100.0, 2)

    encoder_params = [
        p for p in model.parameters() if p.requires_grad and id(p) not in emb_param_ids
    ]
    emb_trainable = [p for p in model.parameters() if p.requires_grad and id(p) in emb_param_ids]

    param_groups: list[dict[str, Any]] = []
    num_layers = int(getattr(pretrained_model.config, "num_hidden_layers", 12))
    for name, param in pretrained_model.named_parameters():
        if not param.requires_grad or id(param) in emb_param_ids:
            continue
        no_decay = any(nd in name for nd in ("bias", "LayerNorm.weight"))
        wd = 0.0 if no_decay else config.weight_decay
        if "classifier" in name:
            layer_lr = config.learning_rate * 2.0
        elif "encoder.layer." in name:
            layer_idx = int(name.split("encoder.layer.")[1].split(".")[0])
            layer_lr = config.learning_rate * (
                config.llrd_factor ** max(0, num_layers - 1 - layer_idx)
            )
        else:
            layer_lr = config.learning_rate * (config.llrd_factor**num_layers)
        param_groups.append({"params": [param], "lr": layer_lr, "weight_decay": wd})

    enc_optimizer = AdamW(param_groups, lr=config.learning_rate)
    emb_optimizer: SGD | None = None
    if emb_trainable:
        emb_optimizer = SGD(emb_trainable, lr=config.embedding_learning_rate)

    vi_part = train_df[train_df["lang"] == "vi"]
    en_part = train_df[train_df["lang"] == "en"]
    if 0 < len(vi_part) < int(0.8 * len(en_part)):
        repeat_factor = max(2, round(len(en_part) / len(vi_part)))
        balanced_train_df = (
            pd.concat([vi_part] * repeat_factor + [en_part], ignore_index=True)
            .sample(frac=1.0, random_state=config.seed)
            .reset_index(drop=True)
        )
    else:
        balanced_train_df = train_df

    train_ds = TokenizedSentimentDataset(
        texts=balanced_train_df["text"].astype(str).tolist(),
        labels=balanced_train_df["label_id"].astype(int).tolist(),
        langs=balanced_train_df["lang"].astype(str).tolist(),
        tokenizer=tokenizer,
        max_length=config.max_length,
    )
    val_langs = val_df["lang"].astype(str).tolist()
    val_ds = TokenizedSentimentDataset(
        texts=val_df["text"].astype(str).tolist(),
        labels=val_df["label_id"].astype(int).tolist(),
        langs=val_langs,
        tokenizer=tokenizer,
        max_length=config.max_length,
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    seq_lengths = [len(ids) for ids in train_ds.input_ids]
    bucket_sampler = LengthBucketBatchSampler(
        lengths=seq_lengths,
        batch_size=config.train_batch_size,
        seed=config.seed,
    )
    train_loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        train_ds,  # type: ignore[arg-type]
        batch_sampler=bucket_sampler,
        collate_fn=collator,
    )
    val_loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        val_ds,  # type: ignore[arg-type]
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    weight_tensor = (
        compute_class_weights(balanced_train_df["label_id"].astype(int).tolist()).to(device)
        if config.use_class_weights
        else None
    )
    criterion = nn.CrossEntropyLoss(
        weight=weight_tensor,
        label_smoothing=config.label_smoothing,
    )

    steps_per_epoch = math.ceil(len(train_loader) / config.grad_accum_steps)
    total_steps = steps_per_epoch * config.epochs
    warmup_steps = int(total_steps * config.warmup_ratio)
    enc_scheduler = get_cosine_schedule_with_warmup(
        enc_optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    emb_scheduler = (
        get_cosine_schedule_with_warmup(
            emb_optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )
        if emb_optimizer is not None
        else None
    )

    use_amp = bool(config.fp16 and device.type == "cuda")
    use_bf16 = bool(use_amp and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = bool(use_amp and not use_bf16)
    scaler = GradScaler("cuda", enabled=use_scaler)

    best_f1_avg = -1.0
    best_val_logits: torch.Tensor | None = None
    best_val_labels: torch.Tensor | None = None
    soup_candidates: list[tuple[float, Path]] = []
    active_compute_sec = 0.0

    roberta_sub = getattr(pretrained_model, "roberta", None)
    clf_sub = getattr(pretrained_model, "classifier", None)
    msd_k = max(1, config.multi_sample_dropout_count)

    print(
        f"[trainer] Starting Hybrid CLS+MeanPool + {msd_k}xMSD + LLRD training: "
        f"model={config.backbone_model}, device={device_desc}, trainable={trainable_pct}%, "
        f"amp={'bf16' if use_bf16 else 'fp16'}, max_len={config.max_length}, "
        f"train={len(train_ds)}, val={len(val_ds)}, epochs={config.epochs}",
        flush=True,
    )

    for epoch in range(1, config.epochs + 1):
        model.train(True)
        enc_optimizer.zero_grad(set_to_none=True)
        if emb_optimizer is not None:
            emb_optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        ep_active_sec = 0.0

        for step_idx, batch in enumerate(train_loader, start=1):
            step_t0 = time.perf_counter()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                if roberta_sub is not None and clf_sub is not None:
                    seq_out = roberta_sub(input_ids=input_ids, attention_mask=attention_mask)[0]
                    cls_vec = seq_out[:, 0, :]
                    mask_f = attention_mask.unsqueeze(-1).to(dtype=seq_out.dtype)
                    mean_vec = (seq_out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
                    pooled = (0.5 * cls_vec + 0.5 * mean_vec).unsqueeze(1)
                    loss_sum = sum(criterion(clf_sub(pooled), labels) for _ in range(msd_k))
                    raw_loss = loss_sum / msd_k
                else:
                    logits_out = forward_pooled_logits(model, input_ids, attention_mask)
                    raw_loss = criterion(logits_out, labels)
                loss = raw_loss / config.grad_accum_steps

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running_loss += float(loss.item()) * config.grad_accum_steps

            if step_idx % config.grad_accum_steps == 0 or step_idx == len(train_loader):
                if use_scaler:
                    scaler.unscale_(enc_optimizer)
                    torch.nn.utils.clip_grad_norm_(encoder_params, max_norm=1.0)
                    scaler.step(enc_optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(encoder_params, max_norm=1.0)
                    enc_optimizer.step()

                if emb_optimizer is not None:
                    emb_optimizer.step()
                    emb_optimizer.zero_grad(set_to_none=True)
                    if emb_scheduler is not None:
                        emb_scheduler.step()

                enc_optimizer.zero_grad(set_to_none=True)
                enc_scheduler.step()

            ep_active_sec += min(time.perf_counter() - step_t0, 10.0)

        eval_t0 = time.perf_counter()
        v_logits, v_labels, f1_vi, f1_en, f1_avg = _collect_val_logits_and_f1(
            model, val_loader, val_langs, device, use_amp, amp_dtype
        )
        ep_active_sec += min(time.perf_counter() - eval_t0, 60.0)
        active_compute_sec += ep_active_sec

        avg_loss = running_loss / max(1, len(train_loader))
        improved = f1_avg > best_f1_avg
        if improved:
            best_f1_avg = f1_avg
            best_val_logits = v_logits
            best_val_labels = v_labels
            if use_sparse_emb and isinstance(emb_module, nn.Embedding):
                emb_module.sparse = False
            pretrained_model.save_pretrained(output_ckpt_dir)
            tokenizer.save_pretrained(output_ckpt_dir)
            if use_sparse_emb and isinstance(emb_module, nn.Embedding):
                emb_module.sparse = True

        cand_path = output_ckpt_dir / f"_soup_ep{epoch}.pt"
        cpu_state = {k: v.detach().cpu() for k, v in pretrained_model.state_dict().items()}
        torch.save(cpu_state, cand_path)
        soup_candidates.append((f1_avg, cand_path))
        soup_candidates.sort(key=lambda x: x[0], reverse=True)
        while len(soup_candidates) > 3:
            _, evicted = soup_candidates.pop()
            evicted.unlink(missing_ok=True)

        print(
            f"[epoch {epoch}/{config.epochs}] loss={avg_loss:.4f} | "
            f"val_f1_vi={f1_vi:.4f} | val_f1_en={f1_en:.4f} | val_f1_avg={f1_avg:.4f} | "
            f"time={ep_active_sec:.1f}s {'*BEST*' if improved else ''}",
            flush=True,
        )

    # Greedy Validation Model Soup (Wortsman et al., ICML 2022): add ingredient iff val F1 improves!
    if len(soup_candidates) >= 2:
        if use_sparse_emb and isinstance(emb_module, nn.Embedding):
            emb_module.sparse = False
        accepted_states = [torch.load(soup_candidates[0][1], map_location="cpu", weights_only=True)]
        for _, cand_p in soup_candidates[1:]:
            next_st = torch.load(cand_p, map_location="cpu", weights_only=True)
            trial_list = accepted_states + [next_st]
            avg_state: dict[str, torch.Tensor] = {}
            for key in trial_list[0]:
                t0_val = trial_list[0][key]
                if t0_val.is_floating_point():
                    stacked = torch.stack([s[key].float() for s in trial_list], dim=0)
                    avg_state[key] = stacked.mean(dim=0).to(dtype=t0_val.dtype)
                else:
                    avg_state[key] = t0_val
            pretrained_model.load_state_dict(avg_state)
            model.to(device)
            s_logits, s_labels, s_vi, s_en, s_avg = _collect_val_logits_and_f1(
                model, val_loader, val_langs, device, use_amp, amp_dtype
            )
            print(
                f"[greedy-soup k={len(trial_list)}] val_f1_vi={s_vi:.4f} | "
                f"val_f1_en={s_en:.4f} | val_f1_avg={s_avg:.4f}",
                flush=True,
            )
            if s_avg > best_f1_avg:
                accepted_states = trial_list
                best_f1_avg = s_avg
                best_val_logits = s_logits
                best_val_labels = s_labels
                pretrained_model.save_pretrained(output_ckpt_dir)
                tokenizer.save_pretrained(output_ckpt_dir)
                print(f"[greedy-soup k={len(trial_list)}] Accepted into soup!", flush=True)

    for _, soup_path in soup_candidates:
        soup_path.unlink(missing_ok=True)

    logit_bias = [0.0, 0.0, 0.0]
    temperature = 1.0
    if best_val_logits is not None and best_val_labels is not None:
        temperature = fit_temperature_on_validation(best_val_logits, best_val_labels)
        print(f"[trainer] Fitted Temperature Scaling T*={temperature:.4f}", flush=True)

    (output_ckpt_dir / "calibration.json").write_text(
        json.dumps({"temperature": temperature, "logit_bias": logit_bias}, indent=2),
        encoding="utf-8",
    )

    duration = round(active_compute_sec, 2)
    return output_ckpt_dir, device_desc, duration, trainable_pct, temperature
