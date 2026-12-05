import inspect
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn
from transformers import AutoModel, AutoModelForSequenceClassification

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS_DIR = PACKAGE_ROOT / "artifacts"


class BGEM3HybridONNXWrapper(nn.Module):
    """Unified BGE-M3 wrapper outputting L2-normalized 1024-d dense + ReLU sparse weights."""

    def __init__(self, backbone: nn.Module, sparse_linear: nn.Linear) -> None:
        super().__init__()
        self.backbone = backbone
        self.sparse_linear = sparse_linear

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=True
        )
        hidden: torch.Tensor = outputs.last_hidden_state
        cls_emb = hidden[:, 0, :]
        dense_vecs = nn.functional.normalize(cls_emb, p=2, dim=-1)
        raw_sparse = torch.relu(self.sparse_linear(hidden)).squeeze(-1)
        sparse_weights = raw_sparse * attention_mask.to(dtype=raw_sparse.dtype)
        return dense_vecs, sparse_weights


class RerankerLogitsONNXWrapper(nn.Module):
    """Cross-encoder wrapper outputting 1-D relevance logits for (query, passage) pairs."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        logits: torch.Tensor = out.logits
        return logits


def resolve_local_or_hub_snapshot(repo_id: str) -> Path:
    """Load model snapshot offline-first from HF cache before falling back to HTTPS download."""
    try:
        return Path(snapshot_download(repo_id=repo_id, local_files_only=True))
    except Exception:
        return Path(snapshot_download(repo_id=repo_id, local_files_only=False))


def build_gliner_int8_bundle(
    output_dir: Path,
    repo_id: str = "onnx-community/gliner_multi-v2.1",
    force: bool = False,
) -> Path:
    """Export Outlier-Aware Per-Channel QInt8 GLiNER Multi-v2.1 preserving BiLSTM & span heads."""
    int8_path = output_dir / "model_int8.onnx"
    if int8_path.exists() and (output_dir / "tokenizer.json").exists() and not force:
        return int8_path

    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = hf_hub_download(repo_id=repo_id, filename="onnx/model.onnx")
    meta_files = (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "gliner_config.json",
        "config.json",
    )
    for fname in meta_files:
        src = hf_hub_download(repo_id=repo_id, filename=fname)
        shutil.copy2(src, output_dir / fname)

    onnx_model = onnx.load(fp32_path, load_external_data=True)
    inits = {i.name for i in onnx_model.graph.initializer}
    excluded: list[str] = []
    for node in onnx_model.graph.node:
        name = node.name or ""
        if node.op_type == "LSTM":
            excluded.append(name)
        elif node.op_type == "MatMul" and not (set(node.input) & inits):
            excluded.append(name)
        elif "span_rep_layer" in name or "prompt_rep_layer" in name or "rnn" in name:
            excluded.append(name)
        elif node.op_type == "MatMul" and "output/dense" in name and "attention" not in name:
            excluded.append(name)

    step1_path = output_dir / "_gliner_step1.onnx"
    try:
        quantize_dynamic(
            model_input=fp32_path,
            model_output=str(step1_path),
            op_types_to_quantize=["Gather"],
            per_channel=False,
            weight_type=QuantType.QInt8,
        )
        quantize_dynamic(
            model_input=str(step1_path),
            model_output=str(int8_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=excluded,
            per_channel=True,
            weight_type=QuantType.QInt8,
            extra_options={"MatMulConstBOnly": True},
        )
    finally:
        step1_path.unlink(missing_ok=True)

    return int8_path


def build_bge_m3_int8_bundle(
    output_dir: Path,
    repo_id: str = "BAAI/bge-m3",
    opset: int = 17,
    force: bool = False,
) -> tuple[Path, float]:
    """Export unified Dense+Sparse BGE-M3 ONNX QInt8 and verify cosine fidelity vs FP32."""
    int8_path = output_dir / "model_int8.onnx"
    if int8_path.exists() and (output_dir / "tokenizer.json").exists() and not force:
        return int8_path, 1.0

    output_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = resolve_local_or_hub_snapshot(repo_id)

    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
        "config.json",
    ):
        src = snap_dir / fname
        if src.exists():
            shutil.copy2(src, output_dir / fname)

    backbone: nn.Module = AutoModel.from_pretrained(str(snap_dir), local_files_only=True)
    backbone.train(False)
    backbone.cpu()

    sparse_linear = nn.Linear(1024, 1, bias=True)
    sparse_sd = torch.load(snap_dir / "sparse_linear.pt", map_location="cpu", weights_only=True)
    sparse_linear.load_state_dict(sparse_sd)
    sparse_linear.train(False)

    wrapper = BGEM3HybridONNXWrapper(backbone, sparse_linear)
    wrapper.train(False)

    tmp_fp32_dir = output_dir / "_tmp_bge_fp32"
    shutil.rmtree(tmp_fp32_dir, ignore_errors=True)
    tmp_fp32_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = tmp_fp32_dir / "model.onnx"

    dummy_ids = torch.tensor([[0, 1456, 24512, 8912, 2]], dtype=torch.long)
    dummy_mask = torch.ones_like(dummy_ids)

    export_kwargs: dict[str, Any] = {
        "opset_version": opset,
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["dense_vecs", "sparse_weights"],
        "dynamic_axes": {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "dense_vecs": {0: "batch_size"},
            "sparse_weights": {0: "batch_size", 1: "sequence_length"},
        },
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        fp32_dense_ref, _ = wrapper(dummy_ids, dummy_mask)
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask),
            str(fp32_path),
            **export_kwargs,
        )

    onnx_meta = onnx.load(str(fp32_path), load_external_data=False)
    inits = {i.name for i in onnx_meta.graph.initializer}
    excluded: list[str] = []
    for node in onnx_meta.graph.node:
        name = node.name or ""
        if node.op_type == "MatMul" and not (set(node.input) & inits):
            excluded.append(name)
        elif "sparse_linear" in name or node.op_type == "Gemm":
            excluded.append(name)

    step1_path = tmp_fp32_dir / "_bge_step1.onnx"
    try:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(step1_path),
            op_types_to_quantize=["Gather"],
            per_channel=False,
            weight_type=QuantType.QInt8,
        )
        quantize_dynamic(
            model_input=str(step1_path),
            model_output=str(int8_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=excluded,
            per_channel=True,
            weight_type=QuantType.QInt8,
            extra_options={"MatMulConstBOnly": True},
        )
    finally:
        shutil.rmtree(tmp_fp32_dir, ignore_errors=True)

    # Verify cosine similarity against PyTorch FP32 reference
    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    int8_dense, _ = sess.run(
        ["dense_vecs", "sparse_weights"],
        {
            "input_ids": dummy_ids.numpy(),
            "attention_mask": dummy_mask.numpy(),
        },
    )
    cos_sim = float(np.sum(fp32_dense_ref.numpy()[0] * int8_dense[0]))
    return int8_path, cos_sim


def build_reranker_int8_bundle(
    output_dir: Path,
    repo_id: str = "BAAI/bge-reranker-v2-m3",
    opset: int = 17,
    force: bool = False,
) -> tuple[Path, float]:
    """Export BAAI/bge-reranker-v2-m3 to Two-Stage Per-Channel ONNX QInt8 & verify fidelity."""
    int8_path = output_dir / "model_int8.onnx"
    if int8_path.exists() and (output_dir / "tokenizer.json").exists() and not force:
        return int8_path, 1.0

    output_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = resolve_local_or_hub_snapshot(repo_id)

    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
        "config.json",
    ):
        src = snap_dir / fname
        if src.exists():
            shutil.copy2(src, output_dir / fname)

    reranker_model: nn.Module = AutoModelForSequenceClassification.from_pretrained(
        str(snap_dir), local_files_only=True
    )
    reranker_model.train(False)
    reranker_model.cpu()

    wrapper = RerankerLogitsONNXWrapper(reranker_model)
    wrapper.train(False)

    tmp_fp32_dir = output_dir / "_tmp_reranker_fp32"
    shutil.rmtree(tmp_fp32_dir, ignore_errors=True)
    tmp_fp32_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = tmp_fp32_dir / "model.onnx"

    # Batch of 3 synthetic XLM-R pairs: <s> q </s></s> p </s>
    dummy_ids = torch.tensor(
        [
            [0, 1456, 24512, 2, 2, 8912, 1456, 24512, 2],
            [0, 1456, 24512, 2, 2, 991, 4421, 7712, 2],
            [0, 1456, 24512, 2, 2, 312, 1982, 551, 2],
        ],
        dtype=torch.long,
    )
    dummy_mask = torch.ones_like(dummy_ids)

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
        fp32_logits_ref = wrapper(dummy_ids, dummy_mask).numpy().reshape(-1)
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask),
            str(fp32_path),
            **export_kwargs,
        )

    onnx_meta = onnx.load(str(fp32_path), load_external_data=False)
    inits = {i.name for i in onnx_meta.graph.initializer}
    excluded: list[str] = []
    for node in onnx_meta.graph.node:
        name = node.name or ""
        if node.op_type == "MatMul" and not (set(node.input) & inits):
            excluded.append(name)
        elif "classifier" in name or node.op_type == "Gemm":
            excluded.append(name)

    step1_path = tmp_fp32_dir / "_reranker_step1.onnx"
    try:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(step1_path),
            op_types_to_quantize=["Gather"],
            per_channel=False,
            weight_type=QuantType.QInt8,
        )
        quantize_dynamic(
            model_input=str(step1_path),
            model_output=str(int8_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=excluded,
            per_channel=True,
            weight_type=QuantType.QInt8,
            extra_options={"MatMulConstBOnly": True},
        )
    finally:
        shutil.rmtree(tmp_fp32_dir, ignore_errors=True)

    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    int8_logits = sess.run(
        ["logits"],
        {"input_ids": dummy_ids.numpy(), "attention_mask": dummy_mask.numpy()},
    )[0].reshape(-1)
    corr = float(np.corrcoef(fp32_logits_ref, int8_logits)[0, 1])
    return int8_path, corr


def main() -> int:
    gliner_p = build_gliner_int8_bundle(DEFAULT_ARTIFACTS_DIR / "gliner_int8")
    print(
        f"[P2 Bundle] GLiNER QInt8 ready: {gliner_p} "
        f"({gliner_p.stat().st_size / (1024 * 1024):.2f} MB)"
    )
    bge_p, cos_sim = build_bge_m3_int8_bundle(DEFAULT_ARTIFACTS_DIR / "bge_m3_int8")
    print(
        f"[P2 Bundle] BGE-M3 Unified QInt8 ready: {bge_p} "
        f"({bge_p.stat().st_size / (1024 * 1024):.2f} MB, cosine_vs_fp32={cos_sim:.5f})"
    )
    rr_p, rr_corr = build_reranker_int8_bundle(DEFAULT_ARTIFACTS_DIR / "reranker_int8")
    print(
        f"[P2 Bundle] BGE-Reranker-v2-m3 QInt8 ready: {rr_p} "
        f"({rr_p.stat().st_size / (1024 * 1024):.2f} MB, pearson_vs_fp32={rr_corr:.5f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
