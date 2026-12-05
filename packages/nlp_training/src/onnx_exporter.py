import inspect
import json
import shutil
from pathlib import Path
from typing import Any

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn
from transformers import AutoModelForSequenceClassification

from src.trainer import forward_pooled_logits, load_multilingual_tokenizer


class SequenceClassificationLogitsWrapper(nn.Module):
    """Uniform ONNX wrapper baking Hybrid CLS+MeanPool, LogitBias, and Temperature into ONNX."""

    def __init__(
        self,
        model: nn.Module,
        temperature: float = 1.0,
        logit_bias: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.temperature = float(max(0.1, temperature))
        bias_vals = logit_bias if logit_bias and len(logit_bias) == 3 else [0.0, 0.0, 0.0]
        self.register_buffer("bias_buf", torch.tensor([bias_vals], dtype=torch.float32))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        raw_logits = forward_pooled_logits(self.model, input_ids, attention_mask)
        bias: torch.Tensor = self.bias_buf  # type: ignore[assignment]
        return (raw_logits + bias.to(dtype=raw_logits.dtype)) / self.temperature


def load_checkpoint_calibration(checkpoint_dir: Path) -> tuple[float, list[float]]:
    """Read fitted validation (temperature, logit_bias) from checkpoint_dir/calibration.json."""
    cal_file = checkpoint_dir / "calibration.json"
    if cal_file.exists():
        try:
            data = json.loads(cal_file.read_text(encoding="utf-8"))
            temp = float(data.get("temperature", 1.0))
            raw_b = data.get("logit_bias", [0.0, 0.0, 0.0])
            bias = (
                [float(x) for x in raw_b]
                if isinstance(raw_b, list) and len(raw_b) == 3
                else [0.0, 0.0, 0.0]
            )
            return temp, bias
        except Exception:
            return 1.0, [0.0, 0.0, 0.0]
    return 1.0, [0.0, 0.0, 0.0]


def load_checkpoint_temperature(checkpoint_dir: Path) -> float:
    """Read fitted validation temperature from checkpoint_dir/calibration.json."""
    temp, _ = load_checkpoint_calibration(checkpoint_dir)
    return temp


def directory_model_size_mb(model_path: Path) -> float:
    """Compute total ONNX file size (including any external .data file) in MiB."""
    total_bytes = model_path.stat().st_size
    ext_data = model_path.with_name(model_path.name + ".data")
    if ext_data.exists():
        total_bytes += ext_data.stat().st_size
    ext_data2 = model_path.with_suffix(".onnx_data")
    if ext_data2.exists():
        total_bytes += ext_data2.stat().st_size
    return round(total_bytes / (1024 * 1024), 2)


def export_and_quantize_onnx(
    checkpoint_dir: Path,
    onnx_fp32_dir: Path,
    onnx_int8_dir: Path,
    opset: int = 17,
    val_calibration_texts: list[str] | None = None,
    max_length: int = 384,
) -> tuple[Path, Path, float, float]:
    """Export calibrated checkpoint to ONNX FP32 and quantize to Outlier-Aware ONNX QInt8."""
    _ = (val_calibration_texts, max_length)
    onnx_fp32_dir.mkdir(parents=True, exist_ok=True)
    onnx_int8_dir.mkdir(parents=True, exist_ok=True)

    temperature, logit_bias = load_checkpoint_calibration(checkpoint_dir)
    tokenizer = load_multilingual_tokenizer(str(checkpoint_dir))
    base_model: nn.Module = AutoModelForSequenceClassification.from_pretrained(
        str(checkpoint_dir), local_files_only=True
    )
    base_model.train(False)
    base_model.cpu()

    wrapper = SequenceClassificationLogitsWrapper(
        base_model, temperature=temperature, logit_bias=logit_bias
    )
    wrapper.train(False)

    dummy = tokenizer(
        "OmniNews AI kiểm chứng xuất mô hình ONNX xuyên ngôn ngữ.",
        return_tensors="pt",
        max_length=32,
        truncation=True,
    )
    dummy_ids = dummy["input_ids"].to(torch.long)
    dummy_mask = dummy["attention_mask"].to(torch.long)

    fp32_path = onnx_fp32_dir / "model.onnx"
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
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask),
            str(fp32_path),
            **export_kwargs,
        )

    onnx_model = onnx.load(str(fp32_path), load_external_data=True)
    onnx.checker.check_model(onnx_model)

    initializer_names = {init.name for init in onnx_model.graph.initializer}
    excluded_nodes: list[str] = []
    for node in onnx_model.graph.node:
        name = node.name or ""
        if node.op_type == "MatMul" and not (set(node.input) & initializer_names):
            excluded_nodes.append(name)
        elif node.op_type == "Gemm" or "classifier" in name:
            excluded_nodes.append(name)
        elif node.op_type == "MatMul" and "output/dense" in name and "attention" not in name:
            excluded_nodes.append(name)

    step1_gather_path = onnx_fp32_dir / "_step1_gather_int8.onnx"
    int8_path = onnx_int8_dir / "model_int8.onnx"
    try:
        # Stage 1: Fast per-tensor QInt8 on 250k-row vocabulary Gather embeddings
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(step1_gather_path),
            op_types_to_quantize=["Gather"],
            per_channel=False,
            weight_type=QuantType.QInt8,
        )
        # Stage 2: High-precision per-channel QInt8 on Linear MatMuls (post-GELU & head kept FP32)
        quantize_dynamic(
            model_input=str(step1_gather_path),
            model_output=str(int8_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=excluded_nodes,
            per_channel=True,
            weight_type=QuantType.QInt8,
            extra_options={"MatMulConstBOnly": True},
        )
    finally:
        step1_gather_path.unlink(missing_ok=True)
        step1_gather_path.with_name(step1_gather_path.name + ".data").unlink(missing_ok=True)

    tokenizer.save_pretrained(onnx_int8_dir)
    for meta_name in ("config.json", "calibration.json"):
        src_meta = checkpoint_dir / meta_name
        if src_meta.exists():
            shutil.copy2(src_meta, onnx_int8_dir / meta_name)

    fp32_mb = directory_model_size_mb(fp32_path)
    int8_mb = directory_model_size_mb(int8_path)
    return fp32_path, int8_path, fp32_mb, int8_mb
