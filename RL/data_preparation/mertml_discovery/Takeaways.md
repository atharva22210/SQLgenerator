# MertML: source suitability investigation

## Question

Can `MertML/refined-sql-create-context` safely expand the initial MySQL-only RL
training pool without a dialect-conversion project?

## Prediction

The publisher's MySQL claim alone is insufficient. Native schema compatibility,
source provenance and actual fixture availability must be checked separately
from a model's semantic approval of the reference query.

## Controlled settings

Source revision: `01b2c292b4f0f4341c7362037380765910f7a3b0`. Original schemas and
queries are unchanged. Single-overall JEV screening uses the same pinned
`jev-1.16.0` and three outcomes as the final preparation work. Sampling is
deterministically stratified by structural query difficulty among parser-qualified
rows, before native-schema exclusions. No data is admitted automatically.

## Measured results

The pinned file contains 11,632 records, with exactly `question`, `context`,
`answer` fields. **11,475 schemas (98.65%) contain VARCHAR without a length.**
None of the 11,632 contexts includes INSERT fixture data. Repository files are
only the JSON, README and `.gitattributes`; there are no populated database
fixtures, database IDs or license file. Dataset-card licensing metadata is absent.

An independent worker ran the exact publisher-style schema
`CREATE TABLE city (City_ID VARCHAR, Population INTEGER);` on native MySQL8.4.13.
It failed with error1064. [Native smoke run](https://modal.com/apps/rl-exp/main/ap-NpydbAOzQeDqb5ggpBBUP4).
SQLGlot accepting a bare VARCHAR does not override that result.

The existing scope-aware static validator accepted 11,371 parser-qualified rows
and rejected 261. Only 156 parser-qualified rows lacked the bare-VARCHAR flag.
These are parser checks, not native execution evidence for the remaining rows.

The semantic sample comprised 35 easy, 45 medium and 20 hard examples. JEV's raw
overall labels were **61 correct, 37 incorrect, 2 insufficient context**. Only
28 had both winning-correct probability and confidence at least .8; these values
are uncalibrated review heuristics. Single-overall judgments cannot be directly
compared with acceptance under the earlier six-aspect protocol.

Exact normalized question matches found 1,411 overlaps with SpiderMan official
train and 178 with its official test; no exact question matches were found in
the available Gretel train/test parquet files. This is neither a semantic
deduplication proof nor a complete pretraining-contamination check.

JEV reported 59,749 input tokens: estimated API charge **$0.001254729** at the
December2026 introductory price. The worker took 43.52 seconds; total discovery,
including implementation and image build, finished within 11 minutes. Modal
CPU costs remain separate. No ingestion expansion was launched.

The machine-readable `summary.json` preserves all counts. Semantic judgments do
not certify executable MySQL schemas. The investigation never constructs data
for missing fixtures or rewrites schema types to make them run.

## Explanation

The source claims to refine `b-mc2/sql-create-context`, but still retains reduced
schemas with unbounded VARCHAR definitions. Some schema primary keys also
describe an arbitrary projected column rather than a verified database key.
These schema choices can alter grouping, row multiplicities and ordering. A
query-level semantic judge can overlook those compatibility problems, so a high
semantic approval rate would not make this an execution-ready source.

## Limitations

The upstream `b-mc2/sql-create-context` card declares CC-BY-4.0 and Spider/WikiSQL
provenance. That is not a verified license grant for every transformation in
this refined repository; its own license is unspecified. Shared normalized
questions indicate possible source overlap; changed reduced schemas prevent
assuming task equivalence. Full SynSQL/StarCoder pretraining documents remain
unavailable. The semantic100 panel is stratified and parser-qualified, so it is
not an unbiased estimate of all 11,632 source rows.

## Next experiment

**Do not expand this source for the first RL run.** Prefer the official populated
SpiderMan databases and the validated NVIDIA pool. A future separate project
could resolve licensing, source database provenance, schema fidelity and native
execution, but it is outside the current deadline and no conversion is attempted.

Sources: [refined repository](https://huggingface.co/datasets/MertML/refined-sql-create-context),
[upstream card](https://huggingface.co/datasets/b-mc2/sql-create-context).
[Completed discovery run](https://modal.com/apps/rl-exp/main/ap-yCFIi7ZjehC2MN3vOcfaaR).
