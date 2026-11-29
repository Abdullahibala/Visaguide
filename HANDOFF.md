# Handoff

## What this project is

VisaGuide is a retrieval-augmented QA system for international students. It answers
questions about study visas, residence permits, work rules, finances and registration
in **Germany and Türkiye** from a corpus of 137 official and university sources, with
quotes that are checked verbatim. See [`README.md`](README.md) for the overview,
results and setup, and `docs/` for the full findings.

Milestones M1–M5 are complete: ingestion, chunking and retrieval, retrieval evaluation,
generation and judge evaluation with validation, then the service, Docker and CI.

## Status (2026-11-29)

All work is merged into `main` (merge commit `b71eeed`, CI green: lint, tests, Docker build).

Done in the sessions of 2026-11-26 to 2026-11-29:

1. **CI check + test fix:** a test hardcoded the default IP-hash salt, so it failed
   with a local `.env` (`953e92d`, on `main`).
2. **README, MIT LICENSE, this file.**
3. **Answer streaming:** `POST /ask/stream` (SSE), the streaming web UI, and an
   incremental JSON answer scanner (`generation/streaming.py`). The JSON parse is safe
   under a mid-stream safety fallback. Dark-mode button contrast now meets WCAG AA.
   Live check: the streamed text equalled the final answer.
4. **Test-set v2 label corrections:** q066 and q076 relabelled answerable; q025 and
   q061 references list every conflicting version. Only correctness was re-judged
   ($0.016). Both columns are reported, with as-labelled as the headline
   (`docs/answer_findings.md`, "Label corrections"). The v1 labels are frozen in
   `eval/testset_v1.jsonl`.
5. **Stress set:** 20 development questions (`eval/stress.jsonl`): false premises,
   dated figures, missing places, out of scope. Results: 7/7 premises corrected,
   13/13 gaps flagged, every answer also read by hand ($0.75).
6. Scripts: `anchor_testset.py --draft/--out`; `run_answer_eval.py --testset` and
   `--split stress`; per-question `category`.

API spend across these sessions: about $0.80.

## What's left

1. ~~Merge into `main`~~ - done 2026-11-29.
2. ~~Fact-check refusals~~ - done (all answers are judged; old runs backfilled; see
   `docs/answer_findings.md`, "Fact-checking refusals"). No wrong facts found, but
   refusals add uncited facts. **Next:** a prompt fix (cite any related facts and set
   coverage `partial`, or state only what is missing), validated on dev + stress.
3. **Fresh human labels:** 20 new ones, to confirm judge rubric v3 without the bias
   of having tuned it on the first 20:
   `python scripts/make_label_sheet.py --exclude eval/human_labels.yaml`. This needs a
   person; the author chose to skip it for now.
4. **Pooled relevance judgement** for retrieval (see `docs/retrieval_findings.md`):
   gold passages are incomplete (q025, q061, q095), so recall is underestimated.
5. **A human-written stress set:** the current one is LLM-written and may share
   blind spots with the generator.
6. Optional: measure lower effort or a smaller model for latency. Thinking time
   comes before the first streamed token.
7. Optional: deploy. Follow README "Deploying": `TRUSTED_PROXY_HOPS=1` on Cloud Run,
   a real `IP_HASH_SALT`, `--max-instances 1`, and a monthly spend limit on the key.
8. Security review leftovers (2026-11-29, not fixed): questions are logged verbatim (mask
   personal data, set log retention); `/health` shows spend and `/docs` is public;
   dependencies, base image, model revisions and CI actions are not pinned to exact
   versions; the "Quote found" badge proves the quote exists, not that the claim next to
   it is true (flag answers containing URLs not in the cited sources).

## Setup

```
uv venv && uv pip install -e ".[dev]"
cp .env.example .env      # set ANTHROPIC_API_KEY and IP_HASH_SALT
python scripts/build_index.py --strategy structure
pytest -q                 # 90 fast tests: fake encoder + fake LLM, no API spend
docker compose up --build
```

`.env`, `data/raw/`, `data/index/` and `logs/` are not committed.

## Known issues

- Small n everywhere: 43 / 7 test questions in v2, and 20 stress questions.
- Undated sources can be quoted for dated questions. The answers label the date, but
  that's a warning, not a refusal.
- Rate limits and the budget cap are per process: run a single instance.
- The `gh` CLI isn't installed on the original machine; CI was checked through the
  GitHub API.
