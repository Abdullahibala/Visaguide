Retrieval results - dev split, n = 24 answerable questions. Brackets: 95% bootstrap CI.

| Chunking | Retriever | R@1 | R@3 | R@5 | R@10 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| structure | dense | 0.271 | 0.417 | 0.458 [0.27-0.67] | 0.500 | 0.384 [0.22-0.56] | 19 | 23 |
| structure | dense_rerank | 0.396 | 0.625 | 0.667 [0.48-0.83] | 0.667 | 0.536 [0.37-0.70] | 992 | 1091 |
