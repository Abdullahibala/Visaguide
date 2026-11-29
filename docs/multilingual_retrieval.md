# Multilingual retrieval (opt-in experiment)

Question: some official pages are in German. Does a multilingual retriever find them
without hurting English retrieval? Every decision below was made on the dev split
(n = 24 answerable). The test split was run once at the end for the chosen
configuration (and the default, as the paired reference); it is a final measurement,
not a tuning step.

## How much of the corpus is German?

Stopword-ratio language check over the 2,139 structure chunks:

| Language | Chunks | Words |
|---|---|---|
| English | 2,078 | 99.1% |
| German | 11 (+2 short ones) | 0.4% |
| Turkish | 5 | 0.3% |
| too short to tell | 45 | 0.1% |

All German chunks come from **one document**, Service Berlin's address registration
page `ge_59b6ca72a2` (English page chrome, German body). A handful of English chunks
quote German terms (Sperrkonto, Anmeldung). Turkish text: two chunks of YÖK's
scholarship page plus a few phrases. Eval questions with German gold: **one**, q073
(dev). The test split has none.

Because n = 1 cannot measure anything, I added **`eval/probes_german.jsonl`**: 11
English questions whose gold passage is German text in `ge_59b6ca72a2` (including the
live example "6 months to register in Berlin?" → "innerhalb von 14 Tagen"). They are
a diagnostic, not a tuning set: written by the retrieval agent after reading the page,
not human-validated, and only the German passage is labelled (an English page that
states the same fact earns no credit). They measure exactly "is the German passage found".

## Dev results (structure chunking, dense top-30 → cross-encoder)

ΔMRR is the paired bootstrap (10,000 resamples) against the default. Latency: p50 per
query on a laptop CPU; the default and the chosen config were re-timed in a quiet run,
values marked * were measured while other jobs shared the CPU (relative only).

| Embedder + reranker | R@1 | R@5 | R@10 | MRR | ΔMRR [95% CI] | R@5 / MRR without q073 | q073 rank | Probes R@5 / MRR (n=11) | p50 ms |
|---|---|---|---|---|---|---|---|---|---|
| **default:** bge-small-en + ms-marco (EN) | 0.396 | 0.667 | 0.667 | 0.538 | – | 0.696 / 0.562 | >10 | 0.000 / 0.000 | 803 |
| bge-small-en, no reranker | 0.250 | 0.500 | 0.708 | 0.414 | −0.124 [−0.27, +0.01] | 0.522 / 0.432 | >10 | 0.091 / 0.018 | 13 |
| multilingual-e5-small + ms-marco (EN) | 0.396 | 0.667 | 0.667 | 0.536 | −0.002 | 0.696 / 0.559 | >10 | 0.000 / 0.013 | 990* |
| multilingual-e5-base + ms-marco (EN) | 0.396 | 0.667 | 0.667 | 0.538 | 0.000 | 0.696 / 0.562 | >10 | 0.091 / 0.018 | 890* |
| bge-m3 + ms-marco (EN) | 0.396 | 0.667 | 0.667 | 0.538 | 0.000 | 0.696 / 0.562 | >10 | 0.000 / 0.015 | 960* |
| bge-small-en + mMiniLM (multilingual) | 0.354 | 0.667 | 0.750 | 0.526 | −0.012 [−0.16, +0.15] | 0.652 / 0.505 | 1 | 0.091 / 0.045 | 2150* |
| multilingual-e5-small + mMiniLM | 0.312 | 0.667 | 0.667 | 0.481 | −0.058 [−0.18, +0.07] | 0.696 / 0.501 | >10 | 0.273 / 0.136 | 2900* |
| multilingual-e5-small + mMiniLM, top-50 | 0.312 | 0.625 | 0.667 | 0.479 | −0.059 [−0.18, +0.07] | 0.652 / 0.500 | >10 | 0.545 / 0.318 | 3100* |
| **multilingual-e5-base + mMiniLM (chosen)** | 0.354 | 0.667 | 0.792 | 0.534 | −0.004 [−0.15, +0.15] | 0.652 / 0.514 | **1** | **0.727 / 0.500** | 1665 |
| bge-m3 + mMiniLM | 0.354 | 0.667 | 0.750 | 0.525 | −0.013 [−0.16, +0.14] | 0.652 / 0.504 | 1 | 0.818 / 0.591 | 1850* |
| bge-m3, no reranker | 0.250 | 0.625 | 0.625 | 0.432 | −0.106 [−0.26, +0.04] | 0.609 / 0.429 | 2 | 0.364 / 0.216 | 109* |
| paraphrase-multilingual-MiniLM + ms-marco | 0.354 | 0.438 | 0.438 | 0.410 | −0.128 [−0.24, −0.04] | 0.457 / 0.428 | >10 | 0.091 / 0.042 | 835* |

mMiniLM = `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`. Reranked modes return 10 hits,
so their R@10 is the reranked top 10.

### What the numbers say

1. **The English reranker undoes any multilingual embedder.** With ms-marco, e5-small,
   e5-base and bge-m3 all give the same dev ranking as the default and 0–1 of 11 probes
   in the top 5. A German chunk gets a low score from an English-only cross-encoder
   however it entered the candidate list.
2. **Both stages have to be multilingual.** The multilingual reranker over bge-small
   candidates fixes q073 (its chunk is at dense rank 17, inside the top 30) but only
   1/11 probes: with bge-small most German gold chunks rank 90–500, outside the 30
   candidates. e5-small brings them to a median rank of about 50, still mostly outside.
   e5-base and bge-m3 get them into the top 30, so the reranker can promote them:
   8/11 and 9/11 probes in the top 5.
3. **English cost: small, not significant, consistent.** The mMiniLM reranker moves the
   same handful of English dev questions down 1–3 places (q017, q023, q047, q051) and
   others up (q013, q056, q093), with every config that uses it. Without q073, dev R@5
   0.696 → 0.652 and MRR 0.562 → 0.514; overall dev MRR −0.004 [−0.15, +0.15]. R@10
   rises (0.667 → 0.792).
4. **e5-base over bge-m3:** similar dev and probe quality, but bge-m3 is a 2.2 GB
   model, took 16 minutes to index on CPU (e5-base: 4 minutes) and 3x slower queries.
5. **paraphrase-multilingual-MiniLM** is significantly worse on English (R@5 −0.23).
   It is a paraphrase model, not a retrieval model.

Not tried: `BAAI/bge-reranker-v2-m3` (568M parameters; 30 pairs per query would take
several seconds on this CPU).

## Final measurement (test split, n = 43, run once)

| Config | R@1 | R@5 [95% CI] | R@10 | MRR [95% CI] | p50 / p95 ms |
|---|---|---|---|---|---|
| default (bge-small-en + ms-marco) | 0.523 | 0.826 [0.71-0.93] | 0.907 | 0.684 [0.56-0.79] | 804 / 1072 |
| multilingual (e5-base + mMiniLM) | 0.453 | 0.884 [0.79-0.97] | 0.919 | 0.672 [0.56-0.77] | 1663 / 1935 |

Paired difference (multilingual − default): R@5 +0.058 [−0.035, +0.163], MRR −0.012
[−0.097, +0.069]. Neither is significant. The test split has no German gold.
Runs: `eval/results/retrieval_test_final-ml-baseline_20261129-201541`,
`eval/results/retrieval_test_final-ml-multilingual_20261129-201710`.

Live example, `scripts/search.py "I heard I have 6 months to register my address after
moving to Berlin. Is that right?" --mode dense_rerank --config configs/multilingual.yaml`:
`ge_59b6ca72a2#s0002` ("innerhalb von 14 Tagen") is now #1. With the default it is not
in the top 12.

## Decision

**Keep the English default; ship multilingual as opt-in.** It fixes the German misses
(dev q073 rank >10 → 1; probes 0/11 → 8/11 in the top 5) and does not measurably hurt
English (dev and test MRR within ±0.012; test R@5 +0.058, not significant). Against it:
German is 0.4% of the corpus with one gold question, retrieval latency doubles (rerank
≈0.8 s → 1.6 s: the multilingual cross-encoder has 12 layers instead of 6), and R@1
drops on both splits. Switch the default if more German-language sources are added,
or if an answer-level dev evaluation (not run here, it costs API money) shows that the
German facts change answers. With top_k = 8 chunks given to the LLM, R@10 matters more
than R@1, which favours the multilingual config.

## How to use it

```
python scripts/build_index.py --config configs/multilingual.yaml --strategy structure
python scripts/search.py "<query>" --mode dense_rerank --config configs/multilingual.yaml
python scripts/run_retrieval_eval.py --split dev --config configs/multilingual.yaml --chunkings structure
python scripts/run_retrieval_eval.py --testset eval/probes_german.jsonl --split all --config configs/multilingual.yaml --chunkings structure
VISAGUIDE_CONFIG=configs/multilingual.yaml <any entry point>   # e.g. the API server
```

The index goes to `data/index_multilingual/structure` (git-ignored). `data/index` is
never touched. `Retriever.load` refuses an index whose embedding model or passage prefix
does not match the config.
