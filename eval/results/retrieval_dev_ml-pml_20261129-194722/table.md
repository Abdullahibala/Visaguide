Retrieval results - dev split, n = 24 answerable questions. Brackets: 95% bootstrap CI.

| Chunking | Retriever | R@1 | R@3 | R@5 | R@10 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| structure | dense | 0.208 | 0.333 | 0.354 [0.19-0.54] | 0.438 | 0.275 [0.14-0.44] | 12 | 13 |
| structure | dense_rerank | 0.354 | 0.438 | 0.438 [0.25-0.62] | 0.438 | 0.410 [0.24-0.60] | 835 | 1284 |
