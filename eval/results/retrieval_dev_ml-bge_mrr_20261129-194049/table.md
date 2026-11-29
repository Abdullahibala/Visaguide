Retrieval results - dev split, n = 24 answerable questions. Brackets: 95% bootstrap CI.

| Chunking | Retriever | R@1 | R@3 | R@5 | R@10 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| structure | dense | 0.250 | 0.417 | 0.500 [0.31-0.71] | 0.708 | 0.414 [0.26-0.58] | 25 | 41 |
| structure | dense_rerank | 0.354 | 0.604 | 0.667 [0.48-0.83] | 0.750 | 0.526 [0.36-0.68] | 2152 | 3447 |
