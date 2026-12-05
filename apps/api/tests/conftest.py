"""Shared pytest hooks & automatic ONNX weight guard for fast, portable CI execution."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.config import get_settings


def _has_local_onnx_weights() -> bool:
    settings = get_settings()
    required = [
        Path(settings.nlp_sentiment_model_dir) / "model_int8.onnx",
        Path(settings.nlp_gliner_model_dir) / "model_int8.onnx",
        Path(settings.nlp_bge_m3_model_dir) / "model_int8.onnx",
        Path(settings.nlp_reranker_model_dir) / "model_int8.onnx",
    ]
    return all(path.is_file() for path in required)


def pytest_collection_modifyitems(
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    """Auto-skip @pytest.mark.onnx tests cleanly when local ONNX weights are absent (e.g. CI)."""
    del config
    if _has_local_onnx_weights():
        return
    skip_onnx = pytest.mark.skip(
        reason="Local ONNX INT8 model weights not present in packages/nlp_training/artifacts"
    )
    for item in items:
        if "onnx" in item.keywords:
            item.add_marker(skip_onnx)
