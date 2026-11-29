Retrieval results - dev split, n = 24 answerable questions. Brackets: 95% bootstrap CI.

| Chunking | Retriever | R@1 | R@3 | R@5 | R@10 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| structure | dense | 0.250 | 0.500 | 0.625 [0.44-0.81] | 0.625 | 0.432 [0.28-0.60] | 109 | 118 |
| structure | dense_rerank | 0.354 | 0.604 | 0.667 [0.48-0.83] | 0.750 | 0.525 [0.36-0.68] | 1854 | 2177 |
