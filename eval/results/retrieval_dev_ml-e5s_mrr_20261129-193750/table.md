Retrieval results - dev split, n = 24 answerable questions. Brackets: 95% bootstrap CI.

| Chunking | Retriever | R@1 | R@3 | R@5 | R@10 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| structure | dense | 0.271 | 0.417 | 0.458 [0.27-0.67] | 0.500 | 0.384 [0.22-0.56] | 30 | 59 |
| structure | dense_rerank | 0.312 | 0.562 | 0.667 [0.48-0.83] | 0.667 | 0.481 [0.32-0.64] | 2915 | 3201 |
