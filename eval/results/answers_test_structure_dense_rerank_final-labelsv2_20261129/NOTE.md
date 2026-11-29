# Same answers, corrected labels (test set v2)

Not a new generation run. `answers.jsonl` is copied unchanged from
`answers_test_structure_dense_rerank_final-judgev3_20261119-020537`, and so is
every judgment except the **correctness** verdicts of four questions, which were
re-judged (judge rubric v3, `claude-sonnet-5-5`, $0.016) against their revised
reference answers in `eval/testset.jsonl` (v2):

| Question | Change | Correctness verdict v1 → v2 |
|---|---|---|
| q066 | unanswerable → answerable (fees differ by nationality) | — → correct |
| q076 | unanswerable → answerable (no extension beyond 18 months) | — → correct |
| q025 | reference lists both conflicting versions (METU vs. migration authority) | incorrect → correct |
| q061 | reference lists all three permit durations (1–2 / 2 / 3 years) | partial → correct |

Faithfulness and citation scores are unchanged (they don't depend on labels).

**Bias warning:** these four errors were found by analysing the system's failures,
so every correction moves the score up. No symmetric audit (looking for answers
scored correct that a careful reviewer would mark wrong) was done. Report these
numbers next to the as-labelled ones, never instead of them. The original labels
are frozen in `eval/testset_v1.jsonl`.
