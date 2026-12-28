# Semantic audit of actual Qwen SFT SQL labels

## Question

How often does JEV accept the Qwen-generated SQL actually available to the
starting SFT checkpoint, rather than unused original Gretel reference queries?

## Prediction

Unmeasured beforehand: Qwen regeneration may repair some source-label issues,
but teacher output, parsing and fixture agreement cannot guarantee semantics.
No numerical acceptance prediction was recorded.

## Controlled settings

Audit the exact `qwen-coder7b-full-c200-plus-zero-v2/tokenized` release. Its
manifest SHA256 `6773605510e81731e3d38f66c03e9f8250861b3b56ad56d093e2874b6f50248d`
matches the saved configuration for `qwen-filtered-high-token-share-8m-20261215-v1`.
Sample50 TRAIN rows per zero/low/medium/high budget, seed317, with200 distinct
source IDs. High rows are restricted to the same7,454 admission-audited source
IDs used by the checkpoint. Selected Parquet shard checksums are verified.
Sampling concerns the eligible training pool, not proof every selected row was
drawn during its8M-token run.

Recover exact questions, schemas and assistant SQL from saved token IDs and
assistant-mask boundaries; no answers are regenerated. JEV sees the final SQL,
question, schema and supplied original fixture INSERTs. Neither the old Gretel
query nor Qwen's reasoning is given as authority. Reuse model `jev-1.16.0`, the
same six-aspect rubric and confidence routing used for the raw Gretel audit.
No GPU, weight updates, dataset edits or new fixture generation.

## Measured results

| Budget | Sample | Accepted proxy | Flagged incorrect proxy | Needs review |
|---|---:|---:|---:|---:|
| Zero | 50 | 28 | 7 | 15 |
| Low | 50 | 37 | 2 | 11 |
| Medium | 50 | 31 | 5 | 14 |
| High, filtered pool | 50 | 28 | 3 | 19 |
| Total | 200 | 124 (62%) | 17 (8.5%) | 59 (29.5%) |

All200 requests completed; none unavailable. SQLGlot parsed all200 queries,
which does not establish native MySQL execution success. Native execution was
not repeated by this semantic audit. Reasoning faithfulness was outside scope.

Unthresholded overall choices:159 correct,38 incorrect,3 insufficient context.
The headline routing requires both overall confidence and selected-label
probability>=.8; accepted_proxy also excludes incorrect aspect choices. Thus
some lower-confidence incorrect/correct choices enter needs_review.152 examples
had all six choices correct, without imposing the overall confidence threshold.
These are distinct statistics, not conflicting accuracy estimates.

Incorrect aspect choices overlap: filters37, projection12, aggregation10,
joins9, ordering6. Do not sum these as independent bad examples.

## Representative inspected problems

- Arctic species: Qwen filters `ocean = 'Arctic'`, while supplied records use
  `'Arctic Ocean'`. This is a literal/fixture mapping error despite valid syntax.
- Sustainable suppliers: Qwen joins on `materials.supplier_id`, but the supplied
  materials table has no such column or declared supplier relationship.
- Seattle crimes: Qwen emits `MAX(COUNT(*))` without a separate aggregation
  level. SQLGlot constructs an AST, but this is an invalid native aggregate use.
- A high-budget Denver/Seattle answer inner-joins both city lists on one ID,
  rather than correctly combining the two city populations. Its prior admission
  audit illustrates that a fixture-agreement label alone is not semantic proof.

These spot checks support concrete concerns; they are not independent manual
verification of all17 flags or all59 review cases.

## Explanation and limitations

The Qwen targets have materially higher JEV acceptance in this sample than the
previous unused-raw-Gretel pilot (39/200), but that is NOT a paired comparison:
questions, SQL complexity, schemas and selection rules differ. This cannot
measure the causal improvement from regeneration or the entire dataset's true
error rate. Balanced budget sampling is not token-weighted training exposure.
JEV confidence is uncalibrated and judgments may be wrong. High fixture filtering
also cannot remove every semantic issue, especially coincidental empty matches.

These are already eligible SFT training labels, not uncontaminated new RL data.
Do not silently promote them into a curriculum that requires unused tasks.

## Validation and next step

Compilation and whitespace checks passed. Exact release identity, sampled shard
hashes, high-pool membership, role boundaries and true EOS were checked. The
first reporting attempt had a duplicate result-field error after judgment; it
was fixed and all200 saved request caches were reused with no repeat calls.

Review the flagged and uncertain labels against their complete fixtures before
deciding on cleanup. Preserve the current training release; no automatic label
rewriting, dataset filtering or model training was started.

## Artifacts

Persistent: `sqlgen-sft-data:/sft/analysis/qwen-training-label-jev200-20261228-v1/`.
Files: panel.json, selection.json, results.json, summary.json and exact-request
JEV case caches. Local copies: `results/`. Code: run.py.
Completed report: https://modal.com/apps/rl-exp/main/ap-ry1FCpPxJqBljHrjtbVa6Z
