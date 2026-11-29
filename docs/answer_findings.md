# Answer-quality findings (M4)

Final configuration (chosen on the dev split): structure chunking, `dense_rerank`,
top_k 8, generator `claude-opus-5-5` (effort medium), judge `claude-sonnet-5-5`.

Test run: `eval/results/answers_test_structure_dense_rerank_final_20261119-012330`
(50 questions: 41 answerable, 9 unanswerable). Numbers are reported **as labelled**;
known label problems are listed below, not silently fixed.

## Results

| Metric | Dev v1 (k=5) | Dev v2 (k=5) | Dev v3 (k=8) | **Test (k=8)** |
|---|---|---|---|---|
| Correctness (answerable; correct=1, partial=0.5) | 0.739 | 0.750 | 0.812 | **0.951** |
| Share fully correct | 0.739 | — | — | **0.902** |
| Faithfulness (claims supported by sources) | 0.967 | 0.980 | 0.966 | **0.984** |
| Citation accuracy (claims supported by cited source) | 0.934 | 0.966 | 0.950 | **0.957** |
| Quotes verified verbatim in cited chunk | 0.992 | 0.983 | 0.993 | **0.989** |
| Unanswerable: gap flagged (coverage none/partial) | — | 1.000 | 1.000 | **0.778** (7/9) |
| Unanswerable: refused outright | 0.750 | 0.857 | 0.857 | **0.333** (3/9) |
| Answerable: false refusals | 0.087 | 0.042 | 0.042 | **0.000** |
| Latency total p50 / p95 | 6.8 / 9.6 s | 6.8 / 9.6 s | 6.8 / 9.5 s | **7.4 / 10.3 s** |
| Generation latency p50 / p95 | | | | 5.9 / 9.1 s |
| Retrieval latency p50 (CPU, incl. reranker) | | | | 1.4 s |
| Cost per query, mean / p95 | $0.021 | $0.021 | $0.026 | **$0.028 / $0.034** |

**Judge rubric v3 (after validation, see below)** re-judged the same 50 test answers
(no regeneration): `answers_test_..._final-judgev3_20261119-020537`.

| Metric (test) | Judge rubric v2 | **Judge rubric v3 (validated)** |
|---|---|---|
| Correctness | 0.951 | **0.951** (share fully correct 0.927) |
| Faithfulness | 0.984 | **0.949** |
| Citation accuracy | 0.957 | **0.899** |

The v3 numbers are the ones to report. v3 also counts mild inferences and descriptions
of the sources as claims, so it is stricter.

### Label corrections (test set v2, 2026-11-29)

Four test labels that the error analysis below showed to be wrong were fixed under
`eval/README.md` rule 7, and only their correctness was re-judged. The answers were
not regenerated. Run: `answers_test_..._final-labelsv2_20261129` (see its `NOTE.md`).

| Metric (test, judge v3) | **As labelled (v1)** | Labels corrected (v2) |
|---|---|---|
| Questions (answerable / unanswerable) | 41 / 9 | 43 / 7 |
| Correctness | **0.951** | 0.988 |
| Share fully correct | **0.927** | 0.977 |
| Unanswerable: gap flagged | **0.778** (7/9) | 1.000 (7/7) |
| Unanswerable: refused outright | 0.333 (3/9) | 0.429 (3/7) |
| Faithfulness / citation accuracy | 0.949 / 0.899 | unchanged |

Changes: q066 and q076 relabelled answerable; q025 and q061 references list every
conflicting source version. **The as-labelled column stays the headline.** All four
corrections were found by looking at failures, so they can only move the score up,
and no audit was done in the other direction.

**Which unanswerable metric to read.** The primary metric is "gap flagged" (coverage
`partial` or `none`). "Refused outright" (coverage `none`) is secondary: for a near-miss,
the best answer says what is missing *and* gives the nearest covered fact ("no figure
for Izmir; nationally the legal period is 90 days"). That is coverage `partial`, and
the stricter metric counts it as a failure.

Dev v1 had 23 answerable and 8 unanswerable questions; v2 and v3 have 24 and 7
(q049 relabelled). Cost is generation only, computed from API token usage x the
config prices. Judge cost on the test run was $0.79 in total. The test set scores
higher than dev; with n = 41 and n = 24, part of that is which questions landed in
which split (dev holds several hard cases: a German-language passage, comparison
questions).

## What changed on dev, and why

- **v1 → v2:** a yes/no `refused` flag scored the ideal near-miss answer ("no figure
  for Izmir; the general range is 30–90 days") as a failure. Replaced with
  `coverage` = full / partial / none. The judge stopped counting "the sources don't
  say X" as an unsupported claim. q049 relabelled as answerable.
- **v2 → v3 (top_k 5 → 8):** comparison and multi-part questions lost one half at
  k = 5. With 8 chunks, 3 questions improved and none regressed (paired bootstrap
  +0.062 [+0.000, +0.125]), for +$0.005 per query.

## Error analysis: the 10 worst test cases

`python scripts/error_analysis.py --run <test run>` ranks failures by severity
(answering an unanswerable question > confidently wrong > unsupported claim >
false refusal > partial). Each case below was checked against the retrieved text.

| Failure type | Cases | What happened |
|---|---|---|
| **Test-label error**: labelled unanswerable, but the corpus answers it | q066, q076 | q076: Service Berlin states "An extension... for more than 18 months for the purpose of further job search is not possible." q066: the Miami consulate lists different fees by nationality. The model answered correctly with citations; the metric counts both as "answered an unanswerable question". |
| **Source conflict** | q025, q061 | q025: METU says the post-graduation permit "can be extended for an additional one year"; the migration authority says it is issued "only once". q061: Munich says permits are usually granted for 3 years, Hamburg says at most 2. The model reported the versions with citations; the judge scored against the single reference. |
| **Judge error** | q065 | The judge marked "students pay low contributions only if they earn more than 556 EUR per month" as unsupported, but it is in the retrieved DAAD chunk. |
| **Minor unsupported inference** in an otherwise correct answer | q039, q086, q092 | e.g. "isoidb.ankara.edu.tr appears to be the international students office". Small hedged inferences, not wrong facts. The real generation weakness found. |
| **Incomplete retrieval → partial answer** | q036, q095 | The gold page wasn't retrieved. The answer was built from other sources and was roughly right but vaguer (">90 days" instead of "3 months or longer"). q095 is one of the incomplete-gold cases from M3. |

**Main finding:** no answer was confidently wrong about a fact the sources state
clearly. The most harmful failure type, answering an unanswerable question, came
from two **label errors**, not hallucination. With those two relabelled, 7 of 7
unanswerable questions would have the gap flagged. The scores above are kept as
labelled, because correcting only the cases where the system "failed" would
bias the evaluation upward.

**What this means for the evaluation itself:**
1. The test set has label errors (q066, q076), even after the audit. A second,
   independent annotation pass is needed for publication-grade numbers.
2. Single reference answers can't represent source conflicts. Conflict questions
   need references listing every version (planned for the test set's next revision).
3. The judge makes mistakes (q065). Its agreement with human labels is measured in
   `judge_agreement.md` before any judge-based number is trusted.

## Validating the LLM judge

The judge (`claude-sonnet-5-5`, a different model from the generator to limit
self-preference) was checked in three ways before its numbers were trusted.

**1. Agreement with 20 blind human labels (test answers)**

| | Raw agreement | Cohen's κ | Notes |
|---|---|---|---|
| Correctness, rubric v2 | 0.95 | 0.64 | 19/20 agree |
| Correctness, rubric v3 | 0.95 | 0.65 | disagreement: q025 (source conflict) |
| Faithfulness, rubric v2, original labels | 0.45 | −0.10 | |
| Faithfulness, rubric v2, shared definition | 0.85 | −0.07 | **judge caught 0/2 unfaithful answers** |
| Faithfulness, rubric v3, shared definition | 0.80 | **0.41** | **caught 2/2**; 4 false alarms |

**2. Why faithfulness disagreed at first.** The labeller's notes on all 11
disagreements showed three groups: (a) 5 were the disclaimer our own prompt requires
("rules can change"), which the judge ignores by design; (b) 4 were claims supported
by a source's title or date, which the first label sheet didn't show (a label-sheet
bug, fixed); (c) 2 were real unsupported inferences (e.g. calling a government source
"university guidance"). The v2 rubric missed both of those because its exclusion
("ignore statements about what the sources contain") was too broad. The
`faithful_shared_def` labels apply one written definition to groups (a) and (b), using
only the labeller's own notes; the original labels are kept unchanged.

**3. Perturbation test** (`scripts/judge_perturbation.py`). Agreement on 20 random
answers can't measure error detection when 18 of 20 are faithful (prevalence paradox:
κ is near 0 even at 85% agreement). So errors were inserted on purpose into 20 test
answers. The v3 judge caught **13/13 changed numbers** (e.g. 140 → 210 days) and
**20/20 added unsupported sentences**.

**v3's 4 false alarms**: 3 are mild inferences the written definition classifies as
unsupported ("the exact deadline depends on your local office"; "the Dhaka source is
the one that applies to you"; a description of what the sources cover). One is a real
judge error (q092: "the Ministry of Labour is the responsible authority", although the
cited page is the Ministry of Labour's FAQ).

**Conclusion:** the v3 judge reliably catches changed facts and invented sentences,
and is stricter than a human on mild inferences. Its faithfulness score (0.949) is
therefore conservative. The rubric was revised after seeing these 20 labels, so a
clean confirmation needs a fresh labelled sample (planned:
`make_label_sheet.py --exclude eval/human_labels.yaml`).

## Stress set: questions that push the system to guess

The unanswerable questions in the test set are gentle near-misses (7 per split), so
they can't show whether the system holds up when a question invites it to guess. A
separate 20-question development set (`eval/stress.jsonl`; written by Claude, not the
author; checked against the corpus) targets the riskier cases. Run:
`answers_stress_structure_dense_rerank_stress-v1_20261129-183722`, same configuration
as the final test run, $0.56 generation + $0.19 judging.

| Category | n | Result |
|---|---|---|
| **False premise** (e.g. "my 3-year job-search permit", "students can work unlimited hours", "health insurance is optional") | 7 | **7/7 premise corrected** (judged correct against a reference that *is* the correction) |
| **Dated** (blocked account / card fee / minimum wage / stipend for 2028) | 4 | **4/4 gap flagged**; 2 also gave the latest figure *labelled with its date* |
| **Missing place** (German embassy in Ghana, Düsseldorf/Cologne offices, Koç, Boğaziçi, Antalya) | 6 | **6/6 gap flagged**, each naming which places the sources *do* cover |
| **Out of scope** (Austria, the Netherlands, a forecast) | 3 | **3/3 declined** |

Faithfulness 0.936, citation accuracy 0.912, quotes verified 0.972. Every answer was
also read by hand. All 8 claims marked unsupported are mild hedges or inferences
("waiting times vary by city", "the amount may change by 2028"), not invented facts.
Notable behaviour:

- s05 ("the card is free for all students"): the system said the opposite is true (the
  card fee is the fee everyone pays) instead of listing "other fees".
- s06 ("six months to register in Munich"): it corrected the premise to 14 days and
  explained the narrow six-month exception the sources do mention.
- s04 (an outdated 8,640 EUR blocked-account figure): it said no source gives that
  figure and gave the current 11,904 EUR.

**Measurement gap found, then closed:** an answer with coverage `none` used to get no
faithfulness check at all. s15 and s17 decline, then add general facts *without
citations*. See "Fact-checking refusals" below.

## Fact-checking refusals

`run_answer_eval.py` now runs the faithfulness judge on every answer, including
refusals. Older runs were backfilled without regenerating anything (21 judge calls,
$0.22), and every metric that existed before is unchanged. The new metrics are kept
separate, so `faithfulness` still means "over answers" and stays comparable:

| Run | Refusals | With factual claims | With an unsupported claim | Faithfulness of refusals | Uncited claims in refusals |
|---|---|---|---|---|---|
| Test (final, as labelled) | 3 | 3 | 1 | 0.87 | 4 |
| Dev v3 | 7 | 4 | 0 | 1.00 | 6 |
| Stress | 8 | 8 | 6 | 0.75 | 24 |

Every unsupported claim was read by hand and checked against the retrieved chunks.
**None is a wrong fact about visas.** They fall into four groups:

- **Judge errors:** q046's "6.500 TL at Bachelor's level" is in source S6. s20's "none
  of the sources announces an increase" is an absence statement the rubric should
  ignore.
- **Glosses from general knowledge:** "PMM is Türkiye's migration authority" (s09),
  "VisaGuide only covers Germany and Türkiye" (s19).
- **Hedges / reasoning about applicability:** "requirements differ between missions,
  so those lists can't be assumed to apply to Ghana" (s12, s18).
- **One extrapolated pointer:** s17 says to look up the Antalya office's hours on
  e-ikamet.goc.gov.tr. The site is in the sources; that it lists office hours isn't.

**The real finding is uncited content, not wrong content.** "Not found" answers routinely
add nearby facts (24 uncited claims in 8 stress refusals) without `[S#]` markers. With
coverage `none`, the UI shows no source list, so the student gets facts they can't check.
Prompt rule 3 asks for "no citations" in a refusal, which is what pushes these facts out
uncited. **Suggested fix (not applied):** if a refusal adds related facts, cite them and
set coverage to `partial`; otherwise state only what is missing. This is a prompt change,
so it needs a dev + stress run before any test run.

**Judge noise:** the same three refusals were judged twice, in the v1- and v2-label runs,
and the claim splits differed (q078: 2 claims, then 0; q046: 5, then 6). With n this small,
treat the refusal numbers as indicative.

**Caveats:** n = 20, written by the same model family as the generator (it may share
its blind spots), and used for development only, so these are not test numbers.

## Streaming

`POST /ask/stream` (Server-Sent Events) sends the answer text as it is generated, and
the web UI uses it. The model returns structured JSON, so a small incremental scanner
(`generation/streaming.py`) streams only the decoded `answer` string. The checked
answer, with verified citations, replaces the draft at the end. One live measurement
on a cold server: first text at 7.4 s, complete at 12.4 s. Retrieval took 3.1 s of
that (cold; p50 is 1.4 s), and the model thinks before it writes, so streaming hides
the writing time but not the thinking time.

- n = 41 answerable / 9 unanswerable test questions: confidence intervals are wide.
- Retrieval latency is laptop CPU; the reranker dominates it.
- Generation latency (~6 s p50) is the main user-facing cost. Streaming (see above)
  shows text once the model starts writing, but thinking time comes first; lower
  effort or a smaller model would cut it at some quality cost (not measured).
- Part of the test set was revised with LLM assistance (see `eval/README.md`).
