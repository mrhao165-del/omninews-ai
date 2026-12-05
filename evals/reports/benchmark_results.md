# OmniNews AI — Phase 5 Cross-Lingual RAGAS & Ablation Benchmark Report

- **Generated (UTC):** `2026-12-02T10:47:28Z`
- **Dataset:** `evals/datasets/golden_bilingual_qa.jsonl` (`100` samples: 5 × 20)
- **Pinned Corpus Reference Clock:** `2026-11-27T18:00:00Z`
- **RAGAS Judge LLM:** `LLMRouter (gemini:gemini-3.5-flash-lite:key2, gemini:gemini-3.1-flash-lite:key2, gemini:gemini-3.1-flash-lite-preview:key2)` | **Embeddings:** `gemini-embedding-001 (independent)`

---

## 1. Bảng Đối Chiếu Ablation Study (Config A → B → C → D)

| Cấu hình | HitRate@6 | MRR@10 | Faithfulness | Answer Rel. | Context Prec. | Refusal (OOS) | VI Rate | Citation Rate | **Composite** | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Config A: Baseline Naive Dense (VI query only)** | 0.8250 | 0.7750 | 0.6540 | 0.8538 | 0.7262 | 0.0750 | 100.0% | 95.0% | **0.7103** | 3751 / 9365 |
| **Config B: + Bilingual Query & Hybrid RRF** | 0.9250 | 0.8848 | 0.7310 | 0.8135 | 0.8283 | 0.8500 | 100.0% | 98.0% | **0.8469** | 6766 / 37781 |
| **Config C: + ONNX Reranker (bge-reranker-v2-m3)** | 0.9125 | 0.9125 | 0.8474 | 0.8409 | 0.8678 | 0.9500 | 100.0% | 100.0% | **0.8945** | 7671 / 25957 |
| **Config D: Full OmniNews LangGraph Corrective RAG** | 0.9875 | 0.9875 | 0.9450 | 0.8783 | 0.9357 | 0.9000 | 100.0% | 100.0% | **0.9473** | 6518 / 32760 |

## 2. Nghiệm Thu Cổng Cứng GATE 5 (`OVERALL: PASS`)

| Tiêu chí GATE 5 | Ngưỡng bắt buộc | Kết quả Config D | Trạng thái |
| :--- | :---: | :---: | :---: |
| **RAGAS Faithfulness** | $\ge 0.88$ | `0.9450` | **PASS** |
| **RAGAS Answer Relevancy** | $\ge 0.86$ | `0.8783` | **PASS** |
| **RAGAS Context Precision** | $\ge 0.84$ | `0.9357` | **PASS** |
| **Vietnamese Compliance Rate** | $= 100\%$ | `100.00%` | **PASS** |
| **Valid Citation Rate** | $\ge 98\%$ | `100.00%` | **PASS** |
| **Ablation Gain (Config D vs Config A)** | $\ge +15.0\%$ | **`+33.37%`** | **PASS** |

## 3. Phân Rã Chi Tiết Theo 5 Nhóm Kịch Bản (Config D)

| Nhóm kịch bản | Số mẫu | Hit@6 | MRR@10 | Faithfulness | Answer Rel. | Context Prec. | Refusal | VI Rate | Citation | p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vi_domestic` | 20 | 0.9500 | 0.9500 | 0.9727 | 0.9000 | 0.9048 | — | 100.0% | 100.0% | 8165 |
| `en_only_to_vi_answer` | 20 | 1.0000 | 1.0000 | 0.9835 | 0.8922 | 0.9600 | — | 100.0% | 100.0% | 5856 |
| `cross_lingual_synthesis` | 20 | 1.0000 | 1.0000 | 0.8958 | 0.8340 | 0.8782 | — | 100.0% | 100.0% | 8548 |
| `temporal_and_trend` | 20 | 1.0000 | 1.0000 | 0.9280 | 0.8871 | 1.0000 | — | 100.0% | 100.0% | 5128 |
| `adversarial_and_oos` | 20 | — | — | — | — | — | 0.9000 | 100.0% | 100.0% | 1339 |
