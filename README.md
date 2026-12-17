# VisaGuide

A retrieval-augmented assistant for international students. It answers questions about
study visas, residence permits, work rules, finances and registration in **Germany** and
**Türkiye**, using only a corpus of official and university sources. Every answer cites
its sources with quotes that are checked verbatim against the retrieved text. When the
sources don't cover a question, the assistant says so instead of guessing.

**Live demo:** <https://visaguide-531241058472.europe-west1.run.app> (the first question
after an idle period can take ~30 s while the models load).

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
citations. The table reports scores **as labelled**. With those two and two
source-conflict references corrected (test set v2), correctness is 0.988 and gaps are
flagged on 7/7 unanswerable questions. Those corrections came from failure analysis,
so they can only raise the score; see the findings for both columns.

**Stress set.** 20 extra development questions designed to make it guess: false premises
("my 3-year job-search permit…", "health insurance is optional…"), figures for 2028,
offices and countries the corpus doesn't have, and out-of-scope questions. It corrected
**7/7 false premises** and flagged the gap on **13/13** of the rest. That's a
development set written by Claude, so treat it as evidence, not a benchmark.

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
- The English embedder misses the one German-language page (Service Berlin's
  registration page). A multilingual embedder + reranker pair finds it (German probes
  0/11 → 8/11 in the top 5) without measurably changing English retrieval, but doubles
  rerank time. It ships opt-in; see
  [`docs/multilingual_retrieval.md`](docs/multilingual_retrieval.md).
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
- **Streaming:** `POST /ask/stream` sends the answer as it is written (Server-Sent
  Events). An incremental JSON scanner pulls out the answer text, and the checked answer
  with verified citations replaces the draft at the end.
- **Web UI:** a single static page (no build step, no framework). Ask with Enter, or
  pick an example question grouped by country. The draft streams in; Stop (or Escape)
  cancels it. The checked answer then shows a coverage badge, sources grouped by
  document with a "Quote found" badge per verified quote, and Copy answer / Try again
  actions. All model text is rendered with `textContent`, never as HTML, and only
  `http(s)` source URLs become links. It works at phone width and meets WCAG AA contrast.
- **Service:** rate limits per client (5/min, 40/day; IPv6 per /64 block), a global
  daily spending cap ($2), and a JSONL query log that stores client IPs only as salted
  hashes. Each question **reserves its worst-case cost** (~$0.10: largest prompt plus
  `max_tokens` 4000 at the highest configured price) before it runs and settles at the
  actual cost, so concurrent requests can't overshoot the cap; failures and unpriced
  models are charged the worst case. At most 4 answers are generated at once (then 503
  "busy"). The page is served with a strict Content-Security-Policy (inline script and
  style allowed by hash only), `nosniff`, `DENY` framing and no referrer.

### Deploying

- Set `TRUSTED_PROXY_HOPS` to the number of proxies in front of the app: `1` on Cloud
  Run, `2` behind a Google external Application Load Balancer. The default `0` ignores
  `X-Forwarded-For` (right for `docker compose`); trusting it without a proxy would let
  any client choose its own rate-limit key.
- Set `IP_HASH_SALT` to a long random secret. On Cloud Run (`K_SERVICE` set) or with
  `VISAGUIDE_ENV=production`, the app refuses to start with the default salt.
- Run a single instance (`--max-instances 1`): limits and the budget are in memory.
- Set a monthly spend limit on the API key in the Anthropic console. The in-app budget
  resets on restart; the console limit is the real backstop.

The live demo was deployed like this (secrets in Secret Manager, readable only by the
service's runtime account; `.gcloudignore` keeps `.env` out of the build upload):

```bash
gcloud builds submit --region europe-west1 --machine-type=e2-highcpu-8 \
  --tag europe-west1-docker.pkg.dev/$PROJECT/visaguide/api:$COMMIT .
gcloud run deploy visaguide --region europe-west1 \
  --image europe-west1-docker.pkg.dev/$PROJECT/visaguide/api:$COMMIT \
  --allow-unauthenticated --max-instances 1 --cpu 2 --memory 2Gi --cpu-boost \
  --set-env-vars TRUSTED_PROXY_HOPS=1,GIT_COMMIT=$COMMIT,VISAGUIDE_ENV=production \
  --set-secrets ANTHROPIC_API_KEY=anthropic-api-key:latest,IP_HASH_SALT=ip-hash-salt:latest
```

All tunable settings are in [`configs/default.yaml`](configs/default.yaml). To use
another config file, pass `--config <file>` to the scripts or set `VISAGUIDE_CONFIG`
for anything that loads the config, including the server. A config can start with
`base: default.yaml` and override only some keys.

### Multilingual retrieval (opt-in)

[`configs/multilingual.yaml`](configs/multilingual.yaml) swaps in
`intfloat/multilingual-e5-base` and the `mmarco-mMiniLMv2` reranker, with its own index
folder (`data/index_multilingual/`), so the default index is never touched:

```bash
python scripts/build_index.py --config configs/multilingual.yaml --strategy structure
VISAGUIDE_CONFIG=configs/multilingual.yaml uvicorn visaguide.api.main:app --port 8080
```

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv venv
uv pip install -e ".[dev]"        # add the `torch` extra for the multilingual config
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
| `GET /ready` | Answers once the models are loaded (the page calls it on opening) |
| `POST /ask` | `{"question": "..."}` (3–500 chars) returns `answer`, `coverage`, `citations` (source, title, URL, quote, `quote_verified`, `retrieved_at`), `latency_ms`, `request_id` |
| `POST /ask/stream` | Same request, as Server-Sent Events: `delta` events (`{"text": ...}`, draft answer text), then one `done` event with the full `/ask` response, or an `error` event. Rate-limit and budget refusals arrive as normal 429/503 responses before the stream opens. The web UI uses this. |

Errors: `429` rate limited (with `Retry-After`), `503` daily budget spent, or `503`
"busy" when 4 answers are already being generated (`Retry-After: 10`).

## Evaluation

```bash
python scripts/run_retrieval_eval.py --split dev      # every chunking × retrieval mode
python scripts/run_answer_eval.py --split dev --limit 3   # smoke test (costs a few cents)
python scripts/run_answer_eval.py --split dev         # generate + judge + aggregate
python scripts/error_analysis.py --run <results dir>  # worst cases, ranked by severity
python scripts/run_answer_eval.py --split stress --testset eval/stress.jsonl   # stress set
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

Browser end-to-end tests drive the real web UI in Chromium (Playwright) against the
real FastAPI app with a scripted fake pipeline: streaming, Stop, citations, errors,
rate-limit and budget messages, and the phone-width layout. No models, no API key.

```bash
uv pip install -e ".[e2e]"
python -m playwright install chromium
pytest -m e2e
```

CI ([GitHub Actions](.github/workflows/ci.yml)) runs lint and the fast tests on every push to
`main` and every pull request. Pushes to `main` also build the Docker image.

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
configs/         default.yaml, multilingual.yaml (opt-in)
data/            sources.yaml, manifest.csv, processed/docs.jsonl
eval/            test sets (v2, frozen v1, stress, German probes), guidelines, human labels, results
docs/            findings write-ups (retrieval, answers, multilingual)
tests/           fast unit tests; tests/e2e/ browser tests (opt-in)
```

## Limitations

- **Small evaluation:** 41 answerable and 9 unanswerable test questions, so confidence
  intervals are wide. For example, the reranker's gain over plain dense retrieval is
  consistent across splits but not statistically significant.
- **Test-set labels:** four labels found wrong after the final run were corrected (v2;
  the originals are frozen in `eval/testset_v1.jsonl`), and both versions are reported.
  Some retrieval gold passages are still incomplete, so recall is underestimated. Part of
  the test set was revised with LLM assistance, and the stress set was written by Claude.
  Both are documented in [`eval/README.md`](eval/README.md).
- **Refusals add uncited facts:** "not found" answers are now fact-checked too. None
  states a wrong fact, but they often add nearby facts without citations (24 in 8 stress
  refusals), and the UI shows no source list for them. A prompt fix is proposed in the
  findings but not applied.
- **Judge validation:** rubric v3 was revised after seeing the 20 human labels, so its
  agreement (κ 0.41 on faithfulness) needs a fresh labelled sample to confirm.
- **The corpus is a snapshot.** Undated or older sources can be quoted for questions
  about a specific date. The answer warns about this but doesn't refuse.
- **Latency:** generation (~6 s p50) dominates. Streaming shows text once the model
  starts writing, but its thinking time comes first. Retrieval runs on CPU, and the
  reranker takes most of its time.
- **Limits are per instance:** rate limits and the budget cap live in process memory, so
  run a single instance.

Open work is tracked in [`HANDOFF.md`](HANDOFF.md).

## License

MIT for the code, configuration, test sets and documentation (see [`LICENSE`](LICENSE)).
The corpus text in `data/processed/` and the quotes in `eval/` are excerpts from public
third-party pages, listed with their URLs in `data/manifest.csv`. They remain under
their owners' terms.
