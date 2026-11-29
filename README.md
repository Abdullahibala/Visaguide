# VisaGuide

A retrieval-augmented assistant for international students. It answers questions about
study visas, residence permits, work rules, finances and registration in **Germany** and
**Türkiye**, using only a corpus of official and university sources. Every answer cites
its sources with quotes that are checked verbatim against the retrieved text. When the
sources don't cover a question, the assistant says so instead of guessing.

> Not legal advice. Rules change; the corpus is a snapshot with a `retrieved_at` date
> per source.

## Results

Measured on a held-out test split (50 questions: 41 answerable, 9 unanswerable). Every
configuration choice was made on a separate dev split (31 questions).

| Metric | Test |
|---|---|
| Answer correctness (correct = 1, partial = 0.5) | **0.951** |
| Faithfulness (claims supported by the sources) | **0.949** |
| Citation accuracy (claims supported by the cited source) | **0.899** |
| Quotes found verbatim in the cited chunk | 0.989 |
| False refusals on answerable questions | 0 / 41 |
| Retrieval Recall@5 / MRR (structure chunking, dense + rerank) | 0.768 / 0.644 |
| Latency p50 / p95 | 7.4 s / 10.3 s |
| Generation cost per query (mean) | $0.028 |

Answer metrics come from an LLM judge (`claude-sonnet-5-5`, a different model from the
generator). Before its numbers were trusted, the judge was checked against 20 blind human
labels (correctness κ = 0.65) and with a perturbation test: it caught 13/13 altered
numbers and 20/20 inserted unsupported sentences.

**Unanswerable questions.** In all 7 test questions that the corpus can't answer, the
answer says so in its first sentence. Two more questions labelled unanswerable are label
errors: the corpus does answer them, and the system answered them correctly with
citations. The table reports scores as labelled.

The full write-ups, including error analyses and limitations, are
[`docs/retrieval_findings.md`](docs/retrieval_findings.md) and
[`docs/answer_findings.md`](docs/answer_findings.md).

### What the evaluation found

- Dense retrieval beats BM25 by a wide margin (R@5 +0.29). Questions are written in
  students' own words, and BM25 needs lexical overlap.
- Equal-weight hybrid fusion (RRF) did not help and was sometimes worse than dense alone.
  After cross-encoder reranking, BM25 adds nothing, so the served configuration is dense +
  rerank.
- Chunking strategy (fixed window vs. heading-aware) made no measurable difference.
  Heading-aware chunks were kept because their heading paths make citations readable.
- Raising top_k from 5 to 8 fixed comparison questions that lost one half of their answer.
- No answer was confidently wrong about a fact the sources state clearly. The remaining
  errors are test-set label problems, conflicts between sources, and small hedged
  inferences.

## How it works

```
sources.yaml ──► fetch + clean (HTML, PDF) ──► docs.jsonl + manifest.csv        M1
                                                   │
                          heading-aware chunks (≤200 words)                      M2
                                                   │
question ──► bge-small dense search (top 50) ──► MiniLM cross-encoder rerank ──► top 8 chunks
                                                                                    │
                     claude-opus-5-5: answer + [S#] citations + quotes + coverage   M4
                                                                                    │
                     verbatim quote check ──► FastAPI /ask + web UI                M5
```

- **Corpus:** 137 documents (75 Germany, 62 Türkiye) from government, migration-authority,
  consulate and university pages. `data/manifest.csv` records each document's URL,
  retrieval date, SHA-256 hash and status.
- **Retrieval:** `BAAI/bge-small-en-v1.5` embeddings in FAISS, BM25, RRF fusion and a
  `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker. All four modes are implemented and
  were evaluated.
- **Generation:** each answer reports a `coverage` of `full`, `partial` or `none`, and
  every citation carries a quote that is checked verbatim against the cited chunk.
- **Service:** rate limits per client IP (5/min, 40/day), a global daily spending cap
  ($2, after which `/ask` returns 503), and a JSONL query log that stores client IPs only
  as salted hashes.

All tunable settings are in [`configs/default.yaml`](configs/default.yaml).

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv venv
uv pip install -e ".[dev]"        # CPU-only torch is pulled from PyTorch's index
cp .env.example .env              # set ANTHROPIC_API_KEY and IP_HASH_SALT
```

The cleaned corpus (`data/processed/docs.jsonl`) is committed. The index and raw
downloads are not, so build the index once:

```bash
python scripts/build_index.py --strategy structure
```

Then:

```bash
python scripts/search.py "How much money do I need in a blocked account?"   # retrieval only, free
python scripts/ask.py "How much money do I need in a blocked account?"      # full answer, calls the API
uvicorn visaguide.api.main:app --port 8080                                   # web UI at http://localhost:8080
```

### Docker

```bash
docker compose up --build         # http://localhost:8080
```

The index and both models are built into the image, so the container needs no network
access to Hugging Face. The API key comes from `.env` at runtime and is never part of the
image. The query log is mounted to `./logs`.

### API

| Endpoint | |
|---|---|
| `GET /` | Web UI |
| `GET /health` | Health check |
| `POST /ask` | `{"question": "..."}` (3–500 chars) returns `answer`, `coverage`, `citations` (source, title, URL, quote, `quote_verified`, `retrieved_at`), `latency_ms`, `request_id` |

## Evaluation

```bash
python scripts/run_retrieval_eval.py --split dev      # every chunking × retrieval mode
python scripts/run_answer_eval.py --split dev --limit 3   # smoke test (costs a few cents)
python scripts/run_answer_eval.py --split dev         # generate + judge + aggregate
python scripts/error_analysis.py --run <results dir>  # worst cases, ranked by severity
```

Tune on `--split dev` only. The test split is for the reported numbers. Results are
written to `eval/results/<run>/`. Answer runs save each stage to disk as it finishes, so
`--resume` can continue a run without paying for the same answers twice.

The test set (`eval/testset.jsonl`, 81 questions) was written by hand, following the
guidelines in [`eval/README.md`](eval/README.md). Gold passages are character ranges into
the processed corpus, and `scripts/anchor_testset.py` checks them.

## Tests

```bash
pytest -q              # fast tests: fake encoder + fake LLM, no API key, no spend
pytest -q -m slow      # real models (downloads them)
ruff check src scripts tests
```

CI (GitHub Actions) runs lint and the fast tests on every push and pull request. Pushes to
`main` also build the Docker image.

## Repository layout

```
src/visaguide/
  ingest/        fetch, clean, manifest
  chunking.py    fixed-window and heading-aware chunkers
  retrieval/     dense (FAISS), BM25, RRF, cross-encoder rerank
  generation/    prompts, LLM client, answer + citation checking
  evaluation/    retrieval metrics, LLM judge, agreement, quote anchoring
  api/           FastAPI app, rate limiter, budget cap, query log, static UI
scripts/         command-line entry points (ingest, index, search, ask, evals)
configs/         default.yaml
data/            sources.yaml, manifest.csv, processed/docs.jsonl
eval/            test set, annotation guidelines, human labels, results
docs/            findings write-ups
```

## Limitations

- **Small evaluation:** 41 answerable and 9 unanswerable test questions, so confidence
  intervals are wide. For example, the reranker's gain over plain dense retrieval is
  consistent across splits but not statistically significant.
- **Known test-set issues:** two unanswerable questions are mislabelled (q066, q076).
  Source-conflict questions have a single reference answer (q025, q061). Some gold
  passages are incomplete, so recall is underestimated. Part of the test set was revised
  with LLM assistance, documented in `eval/README.md`.
- **The corpus is a snapshot.** Undated or older sources can be quoted for questions
  about a specific date. The answer warns about this but doesn't refuse.
- **Latency:** generation (~6 s p50) dominates, and answers are not streamed yet.
  Retrieval runs on CPU, and the reranker takes most of its time.
- **Limits are per instance:** rate limits and the budget cap live in process memory, so
  run a single instance.

Open work is tracked in [`HANDOFF.md`](HANDOFF.md).
