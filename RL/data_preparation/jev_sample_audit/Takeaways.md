# JEV: 100 examples per source

## Question

Do the reference MySQL queries answer their natural-language requests, and which
sources need closer review before RL? This is semantic screening, separate from
the unfinished MySQL execution checks.

## Prediction

Unmeasured before the run: simple, well-specified SQL should be easier to judge
than queries requiring business assumptions, time interpretation or narrative
answers. Typed output alone cannot establish semantic correctness.

## Controlled settings

- Frozen post-static-check/dedup panel: SpiderMan, NVIDIA, DataFramer, LogicCat;
  exactly 100 examples each. This is not a sample of all unfiltered source rows.
- Model `jev-1.16.0`; six independent aspect/overall questions per example.
- Full original question/schema/reference, available INSERTs and explicitly
  partial CSV evidence. Four concurrent requests; cached request hashes.
- Correct, incorrect and insufficient-context options; .8 confidence and winning
  probability gates are review heuristics. Aspect contradictions trigger review.
- DataFramer's official test records remain external; no train/eval reassignment.
- CPU only, no policy training, no reward optimization, no data modifications.

## Measured results

All 400 examples received judgments. Four small known-answer controls passed.
These controls check gross API/rubric behavior, not accuracy on complex SQL.

| Source | Raw correct | Raw incorrect | Raw insufficient context | Accepted proxy | High-confidence incorrect proxy | Needs review |
|---|---:|---:|---:|---:|---:|---:|
| SpiderMan | 100 | 0 | 0 | 85 | 0 | 15 |
| NVIDIA | 53 | 45 | 2 | 5 | 8 | 87 |
| DataFramer | 63 | 32 | 5 | 29 | 8 | 63 |
| LogicCat | 31 | 65 | 4 | 8 | 32 | 60 |
| Total | 247 | 142 | 11 | 127 | 48 | 225 |

With n=100 per source, each count is also its sample percentage. The raw
incorrect-label rate is 35.5% overall; the stronger incorrect-proxy gate flags
12%. **Neither is a measured ground-truth dataset error rate.** Review includes
uncertainty and contradictions, not just insufficient-context labels.

| Source | Projection flagged | Joins flagged | Filters flagged | Aggregation flagged | Ordering flagged |
|---|---:|---:|---:|---:|---:|
| SpiderMan | 1 | 2 | 0 | 0 | 2 |
| NVIDIA | 10 | 14 | 50 | 0 | 4 |
| DataFramer | 18 | 18 | 34 | 11 | 14 |
| LogicCat | 50 | 19 | 58 | 16 | 9 |

Aspects overlap; these columns must not be summed into numbers of bad examples.
SpiderMan illustrates judge disagreement internally: overall labels were all
correct, while five aspect-level flags occurred. Additional low confidence also
caused review. Zero raw incorrect labels does not establish a clean source.

Successful API usage, including controls: **2,639,046 input tokens**. Estimated
JEV charge at the published December introductory rate: **$0.05542**. Modal CPU
charges are separate and were not fetched from billing. Failed requests and any
provider-specific billing adjustments are not proven by this estimate.
The recorded 8.56 seconds is the final cached resume, **not total wall time**.
The first pass completed 399 cases; one `max_tokens_exceeded` response required
the documented larger input window. All 400 then completed.

## Explanation and spot checks

Direct inspection of selected flagged questions and queries supports several
specific concerns, without validating every JEV label:

- `dataframer:175`: the request requires multiple critical parameters during
  this quarter. The query accepts a single exceeded threshold, has no grouping
  or distinct-parameter count, and uses only a fixed lower date bound. This is a
  concrete mismatch, although the precise current quarter is itself unspecified.
- `dataframer:204`: the request mentions diagnostics during active operations.
  The query checks existence of mission-level anomaly records but does not
  restrict active mission status or diagnostic equipment status. There are real
  missing requirements; the intended status vocabulary needs clarification.
- `nvidia:REC-1FA491E6-47734`: the request asks for run identifier/timestamp and
  calibration-version/date-range applicability as well as per-version averages.
  The final result returns only model version and average; the requested
  calibration-version metadata is not checked. Some output requirements are
  ambiguous when aggregated, so repair requires clarifying intended granularity.
- `logiccat:train-1289`: asks for pressure and possible shutdown causes. The
  SQL returns a fixed pressure formula and latest reading; it does not produce
  the requested causal analysis. It also does not restrict the reading type to
  temperature. This mixes a SQL task with open-ended scientific interpretation.
- `logiccat:train-1296`: the constant sample-volume calculation is arithmetically
  plausible under a 365-day assumption. Its feasibility discussion is outside
  the SQL result and KB/TB binary-vs-decimal conventions need definition. Do not
  automatically treat the calculation as wrong just because JEV flags it.

These examples motivate source/task-fit review, particularly for LogicCat, and
show why unconditional deletion from a model's labels would be premature.

## Limitations

No independently labeled representative panel has measured JEV precision,
recall or probability calibration here. Full schemas can distract the judge;
partial fixture excerpts can omit necessary mappings. Missing-context options
do not ensure the model uses them correctly. This audit neither proves query
compilation nor completes the larger preparation pipeline, which still retains
its earlier execution-stage TypeError status. Pretraining overlap coverage also
remains incomplete. No source has been automatically dropped.

## Next experiment

Review a stratified set of accepted, flagged and uncertain cases manually before
choosing filtering thresholds. Prioritize LogicCat task fit, NVIDIA predicates
and DataFramer aggregation/time constraints. Finish native MySQL execution and
resolve ambiguous requirements before constructing the final RL train/validation
files. Do not yet optimize RL against this unvalidated judge.

Validation: 24 focused unit tests pass, including malformed probabilities,
contradictory aspects, fixture-path isolation, partial evidence, unchanged source
text and the long-context retry preserving the exact request payload.

Results: `rl-exp/main`, volume `sqlgen-sft-data`,
`/rl_data/rl-mysql-20261226-v1/audit/jev-v1/`.
[Completed audit](https://modal.com/apps/rl-exp/main/ap-3enQIDzQqzCeP4eqRbRu4D).
