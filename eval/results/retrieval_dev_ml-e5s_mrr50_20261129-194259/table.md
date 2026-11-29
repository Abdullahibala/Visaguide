Retrieval results - dev split, n = 24 answerable questions. Brackets: 95% bootstrap CI.

| Chunking | Retriever | R@1 | R@3 | R@5 | R@10 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| structure | dense | 0.271 | 0.417 | 0.458 [0.27-0.67] | 0.500 | 0.384 [0.22-0.56] | 13 | 15 |
| structure | dense_rerank | 0.312 | 0.562 | 0.625 [0.44-0.81] | 0.667 | 0.479 [0.32-0.64] | 3071 | 3867 |
