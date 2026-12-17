# PDF Parser Ablation: `pypdf` vs `pymupdf4llm`

Evaluated on `test_dataset.json` (70 queries) with `hybrid_rerank` (Top-5, threshold `-2.5`):

| PDF Parser | Chunks | Ingest Time (ms) | Hit@K (Count) | MRR@K | NDCG@K | Keyword Cov | Numeric Acc | Abstain Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pypdf` | 356 | 30535 | 1.000 (52/52) | 0.949 | 0.961 | 0.886 | 0.872 | 0.971 (68/70) |
| `pymupdf4llm` | 426 | 90133 | 1.000 (52/52) | 0.978 | 0.982 | 0.885 | 0.729 | 0.986 (69/70) |
