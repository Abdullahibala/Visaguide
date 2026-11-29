Retrieval results - dev split, n = 24 answerable questions. Brackets: 95% bootstrap CI.

| Chunking | Retriever | R@1 | R@3 | R@5 | R@10 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| structure | dense | 0.292 | 0.417 | 0.458 [0.27-0.65] | 0.708 | 0.430 [0.26-0.60] | 33 | 36 |
| structure | dense_rerank | 0.354 | 0.625 | 0.667 [0.48-0.83] | 0.792 | 0.534 [0.38-0.69] | 1782 | 1932 |
