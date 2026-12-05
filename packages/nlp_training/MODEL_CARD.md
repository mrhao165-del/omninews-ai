# OmniNews AI — Consolidated Multilingual ONNX INT8 Model Bundle

This package provides the **zero-PyTorch production ONNX Runtime (`QInt8`) NLP suite** powering real-time Vietnamese (`vi`) + English (`en`) article enrichment, zero-shot NER, cross-lingual event clustering, hybrid Dense+Sparse indexing, and cross-encoder reranking inside **OmniNews AI**.

All 4 models run lock-free on CPU via `onnxruntime` + Rust `tokenizers` within a single `16 GB RAM` Hugging Face Spaces Free Tier container (`OMP_NUM_THREADS=2`, `--workers 1`, `Peak RAM <= 6.0 GiB`).

---

## 1. Model Bundle Inventory (`packages/nlp_training/artifacts/`)

| Subdirectory | Role | Base / Teacher Architecture | Quantization Strategy | Size (Disk) | Single-Doc CPU `p95` (4T) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `onnx_int8` | **Bilingual News Sentiment** (`neg` / `neu` / `pos`) | Full-param fine-tuned `FacebookAI/xlm-roberta-base` (`100%` / `278M` params, `T*=1.2100`) | Two-Stage Dynamic `QInt8` (`Gather` per-tensor + `MatMul` per-channel; FP32 `output/dense` & `classifier`) | **`347.25 MB`** (`-67.27%`) | **`34.52 ms`** (`p50 = 22.33ms`) |
| `gliner_int8` | **Multilingual Zero-Shot NER** (`5` schema entity types) | `onnx-community/gliner_multi-v2.1` | Outlier-Aware Dynamic `QInt8` (protects `BiLSTM`, `span_rep_layer`, `prompt_rep_layer`, dynamic `MatMul`) | **`445.77 MB`** | **`82.42 ms`** (`p50 = 69.97ms`) |
| `bge_m3_int8` | **Unified Hybrid Dense (`1024d`) + Sparse Weights** | `BAAI/bge-m3` | Graph-fused `sparse_linear` head + Per-Channel `QInt8` | **`543.30 MB`** (`-74.88%`) | **`79.01 ms`** (`p50 = 60.02ms`) |
| `reranker_int8` | **Cross-Lingual Pairwise Cross-Encoder** | `BAAI/bge-reranker-v2-m3` | Two-Stage Per-Channel Dynamic `QInt8` | **`544.36 MB`** | **`83.65 ms`** (`p50 = 63.59ms` / pair) |

Total disk footprint for the entire 4-model INT8 suite: **`1,880.68 MB` (~`1.84 GiB`)** — eliminating `torch` and `FlagEmbedding` from the production API container.

---

## 2. Empirical Quality & Anti-Leakage Verification (`GATE 2`)

### 2.1 Fine-Tuned Sentiment Classifier (`onnx_int8` vs PyTorch FP32 Holdout: `500 VI + 500 EN`)
| Metric | PyTorch FP32 | ONNX INT8 | Gate 2 Target |
| :--- | :---: | :---: | :---: |
| **Vietnamese Macro-F1 (`vi`)** | `0.8560` | **`0.8542`** | `>= 0.8400` |
| **English Macro-F1 (`en`)** | `0.9082` | **`0.9093`** | `>= 0.8600` |
| **Overall Macro-F1** | `0.8872` | **`0.8866`** | — |
| **Max F1 Drop (`FP32 -> INT8`)** | — | **`0.18%`** | `<= 1.20%` |
| **Mean Abs Probability Drift** | — | **`0.01337`** | `< 0.0200` |
| **10-bin ECE (`T* = 1.2100`)** | — | **`0.0397`** (`0.0% > 0.999`) | `< 0.0800` |
| **2-vCPU Cloud Latency (`p50 / p95`)** | — | **`28.7ms / 54.6ms`** | Telemetry |

- **Zero Data Leakage Verified:** `0` exact/alnum collisions, `0` shared article group IDs (`id_ban_tin`), `0` pairs with `TF-IDF Cosine >= 0.75` (`max = 0.6812`), and `100%` untouched human labels across validation/holdout.

### 2.2 Retrieval, NER & Event Clustering Fidelity
- **Outlier-Aware GLiNER (`gliner_int8`):** Retains `0.93–0.95` entity confidence (avoiding the collapse to `0.32` seen with naive blind `BiLSTM` quantization) and pairs with an `O(Words)` (`< 0.05ms`) entity alias hash canonicalizer (`100%` overlap on shared EN/VI entities).
- **Fused BGE-M3 (`bge_m3_int8`):** Preserves `0.9844–0.9869` Dense Cosine and `r = 0.9858` Sparse rank correlation vs FP32, enabling `Pairwise F1 = 0.9434` (`Precision = 1.0000`) on 72h cross-lingual event clustering.
- **Cross-Encoder Reranker (`reranker_int8`):** Preserves `r = 0.99951` logit correlation vs FP32 and lifts retrieval `MRR@10` by **`+21.15%`** (`HitRate@5 = 1.0000`).

---

## 3. Standalone ONNX Runtime Usage Example

```python
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_DIR = "packages/nlp_training/artifacts/onnx_int8"
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}

tok = Tokenizer.from_file(f"{MODEL_DIR}/tokenizer.json")
tok.enable_truncation(max_length=384)
sess = ort.InferenceSession(f"{MODEL_DIR}/model_int8.onnx", providers=["CPUExecutionProvider"])

enc = tok.encode("FPT báo lãi kỷ lục nhờ mảng dịch vụ AI tại Nhật Bản và Mỹ.")
logits = sess.run(
    ["logits"],
    {
        "input_ids": np.array([enc.ids], dtype=np.int64),
        "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
    },
)[0][0]
probs = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
pred = int(np.argmax(probs))
print(ID2LABEL[pred], round(float(probs[pred]), 4))
```

---

## 4. Publishing All 4 INT8 Bundles to Hugging Face Hub

```powershell
cd packages/nlp_training
$env:HF_TOKEN="<YOUR_HF_WRITE_TOKEN>"
uv run --project ../../apps/api python -m src.cli publish-bundle --namespace <your-username>
```
