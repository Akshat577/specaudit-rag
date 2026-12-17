# SpecAudit RAG — Ablation Benchmark Report

- **Generated At:** `2026-12-17T13:17:11.597721+00:00`
- **Top-K:** `5` | **Rerank Threshold:** `-2.5`
- **CI Quality Gate:** `PASSED`

| Retrieval Mode | Hit@K | Recall@K | MRR@K | NDCG@K | Keyword Cov | Faithfulness | Abstention Acc | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 1.000 | 1.000 | 0.972 | 0.980 | 0.982 | 1.000 | 0.818 | 8.2 | 9.8 |
| `sparse` | 1.000 | 1.000 | 1.000 | 1.000 | 0.982 | 1.000 | 0.818 | 1.0 | 1.2 |
| `hybrid` | 1.000 | 1.000 | 1.000 | 1.000 | 0.982 | 1.000 | 0.818 | 8.0 | 18.8 |
| `hybrid_rerank` | 1.000 | 1.000 | 0.972 | 0.980 | 0.982 | 1.000 | 1.000 | 665.4 | 734.5 |

## Quality Gate Checks

- PASS: hybrid_rerank Hit@5 = 1.000 >= 0.850
- PASS: hybrid_rerank Abstention Acc = 1.000 >= 0.850
- PASS: hybrid_rerank Faithfulness = 1.000 >= 0.800
- PASS: hybrid_rerank MRR (0.972) >= dense MRR (0.972)
