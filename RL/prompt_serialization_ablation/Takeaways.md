# Exact SFT serialization versus existing RL prompts

## Question
Does the actual original SFT schema/message/token serialization fix malformed
SQL on 50 fresh RL training examples?

## Prediction
Unmeasured beforehand: canonical SFT schema serialization may improve output
if presentation is the primary problem. It must preserve all schema information.

## Controlled settings
Original unchanged 8,000,025-token SFT checkpoint and existing vLLM export;
greedy BF16 inference, temperature 0, no prefix caching, standard paged KV,
chunked prefill, 1,536-token output cap and existing context guard. Two A10
replicas, same example order and settings in both arms. No training, collection,
source dataset modification or reference-query changes.

Select 50 distinct eligible training examples not used in the previous profiling
panel, seed 428: 28 easy, 15 medium, 7 hard; 41 SpiderMan, 3 NVIDIA,
6 generated SQL-first. Include 10 randomly sampled archived zero-budget SFT
controls. Reuse `analyze.schema_only`, `messages.sql_messages` and
`tokenize.prompt_ids` directly. Every CREATE is checked canonically, including
identifiers, qualification, types, keys and relationships. Question and reference
SQL stay bytewise unchanged; answers never enter prompt IDs.

Crucial scope: the exact SFT serializer preserves quoted identifiers and database
qualification. It does not implement an unqualified-name adapter. Existing RL
message/role encoding already matches the SFT encoder exactly on all 50 tasks;
only schema serialization changes. All 10 archived controls reconstruct to
identical prompt IDs after the SFT pipeline.

## Measured results

| Group / presentation | SQLGlot parseable | Native MySQL result matches |
|---|---:|---:|
| RL, existing prompts | 7/50 (14%) | 0/50 (0%) |
| RL, exact SFT serialization | 6/50 (12%) | 0/50 (0%) |
| Archived SFT, original | 10/10 (100%) | 2/3 scorable; 7 unavailable |
| Archived SFT, reconstructed | 10/10 (100%) | 2/3 scorable; 7 unavailable |

All 100 RL outputs have available binary rewards. Of the controls, 5 are
unavailable because supplied archived fixtures do not satisfy the stricter
population requirement; 2 have nondeterministic/session-dependent references.
They are not counted as incorrect. Therefore the controls do not support a
10-example native accuracy estimate. No extra fixtures were populated or
invented to make them scorable.

Paired RL execution gains/losses: 0/0. Parseability gains/losses:
3/4. No execution improvement was observed.

| Reference diagnostic | Existing RL prompts | Exact SFT serialization |
|---|---:|---:|
| Native missing-table errors (1146/1109) | 2 | 0 |
| Native unknown-column errors (1054) | 1 | 2 |
| Parseable outputs with statically undeclared base tables | 4 | 4 |
| Other static column/alias-resolution failures | 3 | 2 |
| Unparseable outputs with name validity undetermined | 43 | 44 |

These are observed error counts, not exhaustive error inventories: parsing and
other early failures can mask bad references. Lower native missing-table counts
therefore do not demonstrate improved schema grounding.

## Representative changes
No reference-execution success improved. A wine-name question gained SQLGlot
parseability, but still used wrong identifiers, changed 2008 to 2012 and was
rejected as an unknown function. A generated Customer_Payments aggregation also
gained parseability but invented Skill/Orbit tables and failed duplicate-alias
checking. Both are parsing-only gains, not correct queries.

An easy question, "How many projects are there?", still failed. Existing output
had malformed FROM/backtick syntax; the SFT-serialized arm failed to provide a
complete final SQL block. A member/rank join question lost parseability and
continued using wrong tables/columns. See `results/report.json` for exact paired
questions, unchanged references, generated SQL and MySQL/parse errors.

## Explanation
The exact production SFT serialization alone does not fix this target-domain
failure. Existing RL prompts already use the same role/message encoder; compact
canonical CREATE formatting changes outputs but did not improve execution on
this panel. Familiar archived inputs retain valid syntax. The remaining gap may
involve multi-table schema grounding, unfamiliar identifiers/qualification,
question distribution and competence on the task, not simply wrapper text.
This does not isolate those causes individually.

## Limitations and next experiment
One selected 50-example sample, one checkpoint, greedy decoding and finite
fixtures. Seven archived controls lack rewards under current verifier rules.
SQLGlot acceptance alone does not guarantee native MySQL validity. A distinct
paired unqualified-name representation test could isolate qualification, but
would be a new adapter experiment, not the exact original SFT pipeline. No such
follow-up, fine-tuning or RL was launched.

## Validation, deadline and artifacts
The serialization-invariant/no-answer-leak unit test passed. The first GPU
startup failed because a shared module imported CPU-only SQLGlot; the import
was moved inside its CPU helper. Preparation was reused and inference resumed.
This delay exceeded the requested 15-minute limit. Further compute was stopped;
the tables above use only completed, saved outputs and scoring. No further
measurement was launched after stopping.

Persistent: `sqlgen-sft-data:/rl_experiments/sft-serialization-paired50-20261228-v1/`
Files: metadata.json, panel.json, control-fixtures.json,
original-generations.json, sft-generations.json, scored.json, report.json.
Local copies: this folder's results/. Source: run.py, generate.py, shared.py.
