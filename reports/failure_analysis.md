# SpecAudit RAG — Empirical Failure Analysis

This document records **8 real failure cases observed during development and benchmarking** across our 12-PDF Materials Science, Solid-State Electrolyte, Metallurgy, and SiC Power MOSFET corpus (`50 dev` + `70 test` queries).

---

### 1. `pypdf` Column Scrambling on Multi-Row Datasheet Tables
* **Affected Cases:** `rohm_sct3080al.pdf` Page 2, `TEST-16`, `TEST-18`, `TEST-20`, `TEST-22`
* **Observed Failure:** `pypdf` read ROHM's multi-column Electrical Characteristics table out of visual order, detaching units (`mΩ`, `μA`, `V`) from their rows (`mΩTvj = 25°C - 80 104`). Overall `hybrid_rerank` `MRR@5` was `0.949` under `pypdf`.
* **Root Cause:** Stream-order PDF text extraction lacks layout/bounding-box table reconstruction.
* **Fix & Result:** Replaced `pypdf` with `pymupdf4llm` Markdown table extraction (`use_ocr=False`), lifting `hybrid_rerank` `MRR@5` from `0.949` to `0.978` and `NDCG@5` from `0.961` to `0.982`.

### 2. Unicode Mathematical Bold Digits Breaking Exact Match (`DEV-20`)
* **Query (`DEV-20`):** *"In Table 2 of the h-BN/polyethylene nanocomposite study, what is the ITC with and without Coulomb contribution?"*
* **Observed Failure:** Ground-truth verification and BM25 failed to match `142` in `arxiv_1711_11201_bn_tim.pdf`.
* **Root Cause:** The PDF encoded Table 2 values using Unicode Mathematical Bold Digits (`𝟏𝟒𝟐± 𝟐𝟕`, codepoints `U+1D7CF`..`U+1D7D7`) rather than ASCII digits.
* **Fix & Result:** Added `unicodedata.normalize("NFKC", text)` inside `_clean_markdown_artifacts()` and evaluation matching, converting mathematical styled digits to canonical ASCII `142`.

### 3. Dense Vector Blindness on Sibling Part Numbers (`TEST-04`, `TEST-06`, `TEST-09`, `TEST-45`)
* **Query (`TEST-45`):** *"Which of the five ROHM SiC MOSFETs (SCT3030AL, SCT3040KL, SCT3060AL, SCT3080AL, SCT3120AL) is rated for 1200 V VDSS..."*
* **Observed Failure:** `dense` (`BAAI/bge-small-en-v1.5`) ranked `rohm_sct3080al` #1 and `rohm_sct3040kl` #4 (`RR = 0.25`); similarly on `TEST-04`, `TEST-06`, and `TEST-09`, `dense` returned sibling ROHM datasheets at rank #1 (`dense` `MRR@5 = 0.921`).
* **Root Cause:** All five ROHM datasheets share >90% identical boilerplate headings, packaging specs, and circuit diagrams, dominating fixed-length dense embeddings.
* **Fix & Result:** Qdrant Native Hybrid RRF (`dense` + `Qdrant/bm25`) anchored exact part tokens, raising `sparse` `MRR@5` to `0.981` and `hybrid_rerank` `MRR@5` to `0.978`.

### 4. BM25 Zero-Hit on Paraphrased / Author-Cited Query (`TEST-15`)
* **Query (`TEST-15`):** *"What are the reported cubic and tetragonal ionic conductivities of LLZO cited in the introduction of Bernstein et al.?"*
* **Observed Failure:** `sparse` BM25 returned `RR = 0.0` (top doc `arxiv_2508_07826_llzo_ga_ce`), missing `arxiv_1209_0690_llzo_phase` in Top-5.
* **Root Cause:** The paragraph containing `σcubic=1.9×10^-4 S/cm` and `σtetra=1.63×10^-6 S/cm` did not repeat `"Bernstein"`, whereas `arxiv_2508_07826` matched `"ionic conductivities"` + `"LLZO"` + `"introduction"` more frequently.
* **Fix & Result:** Hybrid RRF (`dense` + `sparse`) recovered `arxiv_1209_0690_llzo_phase` (`Hit@5 = 1.000`, `52/52`).

### 5. Boilerplate Footer & Plot-Axis Chunks Crowding Out Tables (`TEST-16`, `TEST-46`)
* **Observed Failure:** Under initial `pymupdf4llm` chunking (`517` chunks), ROHM page footers (`www.rohm.com ©2022 ... 1/15`) and Page 5 figure-axis tick strings (`160 140 120 100 ... Power Dissipation : P [W]D`) outranked actual specification tables, yielding `Numeric Acc = 0.595`.
* **Fix & Result:** Filtered boilerplate footer lines, suppressed `<10`-word non-table fragments (reducing index size from `517` to `426` chunks), and weighted Markdown table rows in `_generate_extractive`. `Numeric Acc` jumped from `0.595` to `0.709` (`0.768` in `hybrid`).

### 6. Near-Miss Unindexed Part IDs Fooling the Cross-Encoder (`TEST-53`, `TEST-54`)
* **Query (`TEST-53`):** *"What is the typical RDS(on) at 25°C and gate threshold voltage VGS(th) for ROHM SCT3080AR?"*
* **Observed Failure:** `SCT3080AR` is **not** in the corpus, yet `ms-marco-MiniLM-L-6-v2` scored `rohm_sct3040kl` at `+3.59` because `"RDS(on) at 25°C and gate threshold voltage VGS(th) for ROHM"` matched strongly.
* **Fix & Result:** Implemented `_missing_explicit_part_ids()` in `guardrails/safety.py` to abstain whenever an explicit device code in the query appears in zero retrieved chunks. Test abstention rose to `68/70` (`0.971`).

### 7. Open Gap — Chemistry/Dopant Substitution Near-Miss (`TEST-56`) & Threshold Boundary (`TEST-31`)
* **Observed Failure A (`TEST-56`, False Positive):** Asking about **Ta-doped LLZO** sintered at `1180 °C` scored `+1.70` (above the `-0.5` threshold) against the **Bi-doped LLZO** paper (`arxiv_1902_06831_llzo_bi`). A general-domain MS-MARCO cross-encoder treats `Ta-doped LLZO` and `Bi-doped LLZO` as near-synonyms.
* **Observed Failure B (`TEST-31`, False Negative):** Asking *"Why must adjacent pairs of octahedral lithium sites in cubic garnet never be occupied simultaneously?"* ranked the exact ground-truth paper #1 (`RR = 1.0`), but scored `-0.68`—just `0.18` below the dev-tuned `-0.5` threshold—because the paper uses crystallographic labels (`96h^c`, `24d^c`) rather than `"octahedral lithium sites"`.
* **Next Planned Mitigation:** Add chemical-formula/dopant entity verification alongside device-code verification, and test a domain-adapted reranker (`BAAI/bge-reranker-v2-m3`) or LLM-as-a-Judge entailment check on borderline scores (`[-1.5, +2.0]`).
