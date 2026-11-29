# Handoff

## What this project is

VisaGuide is a retrieval-augmented QA system for international students: it answers
questions about student visas, residence permits, work rules, finances and registration
for **Germany and Türkiye**, from a corpus of official and university sources, with
verbatim-quoted citations.

Pipeline: ingestion (`src/`, M1) → chunking + four retrieval modes incl. hybrid RRF (M2)
→ retrieval evaluation on a hand-written test set (M3) → generation with
`claude-opus-5-5` and an LLM judge `claude-sonnet-5-5`, validated against human labels
and a perturbation test (M4) → FastAPI service + web UI, rate limiting, budget cap,
query log, Docker image, GitHub Actions CI (M5).

Key docs: `docs/retrieval_findings.md`, `docs/answer_findings.md`, `eval/README.md`.

Final configuration: structure chunking, `dense_rerank`, top_k 8. Test-split results
(judge rubric v3): correctness 0.951, faithfulness 0.949, citation accuracy 0.899,
p50 latency ~7.4 s, ~$0.028 per query.

## Setup

```
uv venv && uv pip install -e ".[dev]"
cp .env.example .env      # set ANTHROPIC_API_KEY and IP_HASH_SALT
pytest -q                 # fast tests: fake encoder + fake LLM, no API spend
docker compose up         # service with index and models baked in
```

`.env`, `data/raw/`, `data/index/` and `logs/` are not committed. Rebuild raw data and
the index with the scripts in `scripts/`.

## What this session did

1. **Status review** of milestones M1–M5 (all complete, nothing defined after M5).
2. **CI check:** the last runs on `main` passed both jobs (lint + fast tests, Docker build).
3. **Fixed a local-only test failure** (`953e92d`):
   `test_query_log_has_retrieval_latency_cost_and_no_raw_ip` hardcoded the default IP
   hash salt, so it failed whenever `.env` set `IP_HASH_SALT`. It now uses
   `Secrets().ip_hash_salt`. 75 fast tests pass locally; CI passed on this commit.
4. **Analysed the unanswerable-question behaviour** on the test split (no code changed).
   Finding: the headline "refused outright 3/9" is misleading.
   - All 7 truly unanswerable questions have the gap flagged in the first sentence.
     4 of them are near-miss answers ("no figure for Izmir; nationally it's 90 days"),
     which the v2 rubric deliberately treats as the ideal answer but the
     "refused outright" metric counts as non-refusals.
   - The other 2 (q066, q076) are the label errors already documented: the corpus
     does answer them.
   - Lower faithfulness on q004/q079/q082 comes from meta-claims about the sources
     ("this source is not dated to 2026"), which the stricter v3 judge counts. No wrong
     facts.
   - No prompt change was made: the evidence doesn't call for one, and tuning on the
     test split would contaminate it.

## What's left to do

1. **Fix unanswerable reporting** (cheap, no API calls): make "gap flagged" the primary
   unanswerable metric, keep "refused outright" secondary; relabel q066 and q076 under
   `eval/README.md` rule 7 with notes; report both as-labelled and corrected numbers.
2. **Harder unanswerable dev set** (~$1–2 of API spend): false-premise questions
   ("how do I extend my 3-year job-search permit"), dated questions where only a stale
   figure exists (like q082), and questions naming an office or country the corpus
   lacks. The current unanswerable questions are all gentle near-misses, and n = 7 per
   split is too small to measure any change.
3. **Fresh human labels** to confirm judge rubric v3 without overfitting to the first
   20: `make_label_sheet.py --exclude eval/human_labels.yaml`.
4. **Test set revision:** source-conflict questions need reference answers listing
   every version (q025, q061).
5. **Answer streaming** in the API to hide ~6 s generation latency (planned in M4
   findings; the service does not stream yet: `/ask` returns the full answer).
6. ~~README at the repo root~~ — added (`README.md`). Update its results table if the
   reporting fix in item 1 changes the headline numbers.

## Known issues

- Test set has known label errors (q066, q076) and single-reference conflict questions
  (q025, q061); scores are reported as labelled.
- Small n (41 answerable / 9 unanswerable on test): wide confidence intervals.
- Part of the test set was revised with LLM assistance (see `eval/README.md`).
- Retrieval latency is CPU-bound; the reranker dominates it.
- Stale-figure risk: undated sources can be quoted for dated questions (q082), with
  only a warning.
- The `gh` CLI isn't installed on the original machine; CI was checked through the
  public GitHub API.
