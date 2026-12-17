# SpecAudit RAG

**Production-Grade Hybrid RAG Engine for Engineering Specifications & Technical Datasheets**

SpecAudit RAG eliminates the failure modes of naive "vector-only PDF chat" wrappers on dense technical corpora—where exact part numbers (`SCT3080AL`, `FLT-104`, `LLZO-TA-998`, `TIM-BN-450`), markdown tables, and out-of-scope queries break pure semantic search.

It combines **Qdrant Native Hybrid Search (Dense + BM25 Sparse with Reciprocal Rank Fusion)**, **Cross-Encoder Reranking**, **Confidence-Threshold Abstention & Prompt-Injection Guardrails**, **Structured Observability Tracing**, and an **Automated CI/CD Ablation Quality Gate**.

---

## Architecture

```mermaid
flowchart LR
    Q[User Query] --> INJ[Prompt-Injection Scanner]
    INJ --> EXP[Acronym Query Expansion]
    EXP --> D[Dense Embedder<br/>BGE-small-en-v1.5]
    EXP --> S[Sparse Encoder<br/>Qdrant BM25]
    D --> QDR[Qdrant Hybrid Prefetch<br/>+ Fusion RRF]
    S --> QDR
    QDR --> RER[Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2]
    RER --> GRD{Score >= -2.5?}
    GRD -- No --> ABS[Abstain Safely<br/>Zero Hallucination]
    GRD -- Yes --> GEN[Grounded Synthesizer<br/>Gemini / OpenAI / Ollama / Extractive]
    GEN --> OUT[Cited JSON Response + JSONL/Langfuse Trace]
```

---

## Why This Architecture? (Measured Ablation Results)

Evaluated locally via `specaudit evaluate --gate` on a **22-query golden dataset** ([golden_dataset.json](data/eval/golden_dataset.json)) spanning exact part lookups, markdown table extraction, conceptual engineering queries, multi-constraint selections, and unanswerable/adversarial prompt-injection queries:

| Retrieval Mode | Hit@5 | Recall@5 | MRR@5 | NDCG@5 | Keyword Cov | Faithfulness | Abstention Acc | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 1.000 | 1.000 | 0.972 | 0.980 | 0.982 | 1.000 | 0.818 | 8.2 | 9.8 |
| `sparse` (BM25) | 1.000 | 1.000 | 1.000 | 1.000 | 0.982 | 1.000 | 0.818 | 1.0 | 1.2 |
| `hybrid` (RRF) | 1.000 | 1.000 | 1.000 | 1.000 | 0.982 | 1.000 | 0.818 | 8.0 | 18.8 |
| `hybrid_rerank` | 1.000 | 1.000 | 0.972 | 0.980 | 0.982 | 1.000 | **1.000** | 665.4 | 734.5 |

### Engineering Trade-offs & Failure Analysis
1. **Reranking Latency vs. Guardrail Reliability:** Adding the ONNX Cross-Encoder (`Xenova/ms-marco-MiniLM-L-6-v2`) raises p50 query latency from `8.0 ms` (`hybrid`) to `665.4 ms` on CPU, **but increases Abstention Accuracy from `0.818` to `1.000`** by catching out-of-scope queries that still receive high cosine similarity from dense embeddings.
2. **Table-Preserving Section Chunking:** Markdown tables are never split mid-row (`src/specaudit/ingestion/chunker.py`), preserving column alignment for device comparisons (`SCT3080AL` vs. `SCT3040KL`) and fault tables (`FLT-101`..`FLT-108`).
3. **Known Limitation:** Complex PDFs with multi-column scanned figures (diagrams without selectable text) require an OCR/VLM parser (such as ColPali or Docling VLM) beyond `pypdf` text extraction.

---

## Key Features
- **Qdrant Native Hybrid Search:** Dual named vectors (`dense` cosine + `sparse` IDF-weighted BM25) merged with `Prefetch` + `FusionQuery(Fusion.RRF)`.
- **Pluggable Providers (Runs 100% Locally or with Cloud APIs):**
  - Embeddings: Local ONNX `FastEmbed` (`BAAI/bge-small-en-v1.5`) or OpenAI.
  - Reranker: Local ONNX `TextCrossEncoder` (`Xenova/ms-marco-MiniLM-L-6-v2`) or Cohere Rerank v2.
  - Generation: `extractive` (zero-API deterministic grounded mode), `gemini`, `openai`, or `ollama`.
- **Guardrails & Security:** Query & chunk-level prompt-injection sanitization + logit-threshold abstention.
- **Observability:** Per-request latency waterfall (`query_rewrite_ms`, `retrieval_ms`, `rerank_ms`, `generation_ms`) logged to JSONL (`data/traces/traces.jsonl`) with optional **Langfuse** export.
- **FastAPI + Interactive Inspector UI:** Live mode switching (`dense` / `sparse` / `hybrid` / `hybrid_rerank`), document upload (`.md`, `.txt`, `.pdf`), citation viewer, and ablation dashboard.
- **CI/CD Quality Gate:** `.github/workflows/ci.yml` runs `ruff`, `pytest`, and `specaudit evaluate --gate` on every push.

---

## Quickstart

### 1. Install
```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env
```

### 2. Ingest Corpus & Run Ablation Gate
```bash
specaudit ingest --recreate
specaudit evaluate --gate
```

### 3. Query from CLI
```bash
specaudit query "Compare R_DS(on) at Tj=150°C between SCT3080AL and SCT3040KL" --mode hybrid_rerank
```

### 4. Launch FastAPI + Interactive Inspector UI
```bash
specaudit serve --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000 (UI) or http://127.0.0.1:8000/docs (Swagger)
```

### 5. Docker Compose (App + Qdrant Server)
```bash
docker compose up --build
```
