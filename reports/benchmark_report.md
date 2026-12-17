# SpecAudit RAG — Held-Out Test Ablation Benchmark

- **Generated At:** `2026-12-17T14:08:26.117574+00:00`
- **Split:** `test_dataset` | **PDF Parser:** `pymupdf4llm` | **Top-K:** `5`
- **Abstention Threshold:** `-0.5` (`tuned_on_dev=True`, dev abstention `47/50`)
- **CI Quality Gate:** `PASSED`

| Mode | Hit@K (95% CI) | Recall@K | MRR@K | NDCG@K | KW Cov | Numeric Acc | Faithfulness | Abstain Acc (95% CI) | p50 / p95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `dense` | 1.000 (52/52) [0.93–1.00] | 1.000 | 0.921 | 0.937 | 0.795 | 0.663 | 1.000 | 0.771 (54/70) [0.66–0.85] | 14.4 / 23.1 |
| `sparse` | 0.981 (51/52) [0.90–1.00] | 0.981 | 0.981 | 0.981 | 0.840 | 0.680 | 1.000 | 0.743 (52/70) [0.63–0.83] | 12.5 / 15.6 |
| `hybrid` | 1.000 (52/52) [0.93–1.00] | 1.000 | 0.966 | 0.973 | 0.912 | 0.768 | 1.000 | 0.743 (52/70) [0.63–0.83] | 28.5 / 40.3 |
| `hybrid_rerank` | 1.000 (52/52) [0.93–1.00] | 1.000 | 0.978 | 0.982 | 0.885 | 0.709 | 0.981 | 0.971 (68/70) [0.90–0.99] | 1316.3 / 1592.4 |

## Quality Gate Checks

- PASS: hybrid_rerank Hit@5 = 1.000 (52/52) >= 0.850
- PASS: hybrid_rerank Abstention Acc = 0.971 (68/70) >= 0.850
- PASS: hybrid_rerank Faithfulness = 0.981 >= 0.800
- PASS: hybrid_rerank MRR (0.978) >= dense MRR (0.921)
