# SpecAudit RAG

**Domain-Grounded Hybrid RAG Engine for Materials Science, Metallurgy & Power Semiconductor Specifications**

SpecAudit RAG solves the exact failure modes where standard "vector-only PDF chat" breaks on real engineering documents—identical sibling datasheet templates (`SCT3030AL`, `SCT3040KL`, `SCT3060AL`, `SCT3080AL`, `SCT3120AL`), dense specification tables, Unicode math glyphs, near-miss unindexed part numbers (`SCT3080AR`, `C3M0075120K`), and paraphrased materials science research papers.

---

## Real Public Domain Corpus (12 PDFs, 196 Pages, 426 Chunks)

| Domain | Real Source Documents |
| :--- | :--- |
| **SiC Power MOSFET Datasheets** | ROHM `SCT3030AL`, `SCT3040KL`, `SCT3060AL`, `SCT3080AL`, `SCT3120AL` (17 pp. each) |
| **LLZO Solid-State Electrolytes** | `arXiv:1209.0690` (NRL DFT/MD phase transition), `arXiv:1902.06831` (Bi-doped LLZO), `arXiv:2508.07826` (Ga-Ce co-doped LLZO) |
| **Boron Nitride Thermal Interface Materials** | `arXiv:1512.04586` (h-BN laminates), `arXiv:1711.11201` (h-BN/polymer interfacial thermal transport) |
| **Aerospace & Structural Metallurgy** | `arXiv:1909.12290` (LPBF AM Inconel 718 heat treatments, 62 pp.), `arXiv:2612.15053` (Ti-407 vs Ti-6Al-4V notch fatigue) |

---

## Architecture

```mermaid
flowchart LR
    PDF[12 Real Engineering PDFs] --> PARSE[pymupdf4llm + NFKC Normalization<br/>Table-Preserving Chunker]
    PARSE --> QDR[(Qdrant Hybrid Index<br/>BGE-small Dense + BM25 Sparse)]
    Q[User Query] --> INJ[Prompt-Injection Scanner]
    INJ --> EXP[Acronym Query Expansion]
    EXP --> QDR
    QDR --> RRF[Native Qdrant RRF Fusion]
    RRF --> RER[Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2]
    RER --> PID{Explicit Part ID<br/>in Retrieved Chunks?}
    PID -- No --> ABS[Abstain Safely]
    PID -- Yes --> THR{Rerank Score >= -0.5?<br/>Tuned on 50-Query Dev Split}
    THR -- No --> ABS
    THR -- Yes --> GEN[Grounded Synthesizer + Citations<br/>Gemini / OpenAI / Ollama / Extractive]
```

---

## Empirical Benchmarks (120-Query Dev/Test Split)

### 1. PDF Parser Ablation: `pypdf` vs `pymupdf4llm`
Evaluated on the **70-query held-out test set** ([test_dataset.json](data/eval/test_dataset.json)) using `hybrid_rerank` (see [parser_ablation.md](reports/parser_ablation.md)):

| PDF Parser | Chunks | Ingest Time (ms) | Hit@5 (Count) | MRR@5 | NDCG@5 | Keyword Cov | Numeric Acc | Abstain Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pypdf` (baseline) | 356 | 30,535 | 1.000 (52/52) | 0.949 | 0.961 | 0.886 | 0.872 | 0.971 (68/70) |
| `pymupdf4llm` + hygiene | 426 | 90,133 | 1.000 (52/52) | **0.978** | **0.982** | 0.885 | 0.729 | **0.986 (69/70)** |

*`pypdf` scrambles multi-column ROHM datasheet rows and detaches units (`mΩ`, `μA`); `pymupdf4llm` reconstructs row-aligned Markdown tables and improves `MRR@5` from `0.949` to `0.978`.*

### 2. Retrieval & Guardrail Ablation (Held-Out Test Split, `n = 70`)
The abstention threshold (`-0.5`) was tuned strictly on the **50-query `dev` split** ([dev_dataset.json](data/eval/dev_dataset.json), achieving `47/50` dev abstention accuracy), then frozen and evaluated on the **70-query `test` split** ([test_dataset.json](data/eval/test_dataset.json)) including **10 near-miss unindexed part/chemistry negatives** (`SCT3080AR`, `IMW120R045M1H`, `LAGP`, `316L NIST TN 2230`) and **8 out-of-domain / adversarial prompt-injection queries**:

| Mode | Hit@5 (95% Wilson CI) | MRR@5 | NDCG@5 | KW Cov | Numeric Acc | Faithfulness | Abstain Acc (95% CI) | p50 / p95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `dense` | 1.000 (52/52) `[0.93–1.00]` | 0.921 | 0.937 | 0.795 | 0.663 | 1.000 | 0.771 (54/70) `[0.66–0.85]` | 12.8 / 17.4 |
| `sparse` (`BM25`) | 0.981 (51/52) `[0.90–1.00]` | 0.981 | 0.981 | 0.840 | 0.680 | 1.000 | 0.743 (52/70) `[0.63–0.83]` | 12.3 / 15.3 |
| `hybrid` (`RRF`) | 1.000 (52/52) `[0.93–1.00]` | 0.966 | 0.973 | **0.912** | **0.768** | 1.000 | 0.743 (52/70) `[0.63–0.83]` | 27.3 / 39.1 |
| `hybrid_rerank` | 1.000 (52/52) `[0.93–1.00]` | **0.978** | **0.982** | 0.885 | 0.709 | 0.981 | **0.971 (68/70)** `[0.90–0.99]` | 1316.3 / 1592.4 |

### Key Takeaways
* **Why Hybrid beats Dense-Only:** All five ROHM datasheets share >90% identical boilerplate prose, causing `dense` to rank wrong sibling MOSFETs #1 (`MRR@5 = 0.921`, e.g., `TEST-45` `RR = 0.25`). BM25 anchors exact part IDs (`sparse MRR = 0.981`), while dense recovers paraphrased/author-cited queries where BM25 misses (`TEST-15`, `sparse RR = 0.0`).
* **Why Rerank + Part-ID Guardrail matters:** `dense` (`54/70`) and `hybrid` (`52/70`) confidently hallucinate answers on near-miss unindexed parts (`SCT3080AR`, `IMW120R045M1H`). Adding the Cross-Encoder + dev-tuned threshold + explicit part-ID verification raises held-out **Abstention Accuracy to `97.1%` (`68/70`)** at a CPU reranking cost of `1.32s` p50.

---

## Real Failure Analysis
Full details of **8 observed failure cases** (with root causes and fixes) are documented in [reports/failure_analysis.md](reports/failure_analysis.md), including:
1. **`pypdf` column scrambling** on ROHM Page 2 Electrical Characteristics tables (`MRR 0.949 -> 0.978`).
2. **Unicode Mathematical Bold Digits** (`𝟏𝟒𝟐± 𝟐𝟕`) in `arXiv:1711.11201` breaking exact matches before `NFKC` normalization.
3. **Boilerplate footer & plot-axis chunk pollution** (`517 -> 426` chunks; `Numeric Acc 0.595 -> 0.709`).
4. **Open chemistry near-miss (`TEST-56`):** Asking about **Ta-doped LLZO** still scored `+1.70` against the **Bi-doped LLZO** paper on `ms-marco-MiniLM-L-6-v2` (requires chemical-formula entailment checks).
5. **Paraphrase boundary (`TEST-31`):** Crystallographic paraphrase (`"adjacent pairs of octahedral lithium sites"` vs `"96h^c sites"`) ranked #1 (`RR = 1.0`) but scored `-0.68`—just below the `-0.5` dev-tuned threshold.

---

## Quickstart

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env

# Ingest all 12 real PDFs into Qdrant (pymupdf4llm)
specaudit ingest --recreate

# Tune threshold on dev (50 queries) + evaluate held-out test (70 queries) + CI gate
specaudit evaluate --gate

# Compare pypdf vs pymupdf4llm on the real corpus
specaudit compare-parsers

# Launch FastAPI + Inspector UI (http://127.0.0.1:8000)
specaudit serve --host 127.0.0.1 --port 8000
```

*(Set `LLM_PROVIDER=gemini` with `GEMINI_API_KEY=...` or `LLM_PROVIDER=openai` with `OPENAI_API_KEY=...` in `.env` and pass `--llm-judge` to `specaudit evaluate` for LLM-as-a-Judge faithfulness scoring.)*
