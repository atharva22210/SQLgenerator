# MySQL dataset collection and source audit

The goal is about 4,000 training and 400–500 validation examples, with a varied
SQL difficulty distribution. Source quotas and the approximate 35/45/20
easy/medium/hard target yield to validity, diversity and leakage prevention.

## Sources and official split boundaries

| Source | Intended role | Pinned revision |
|---|---|---|
| [SpiderMan](https://github.com/cloudera/spiderman) | Official train candidates, official test preserved | fbda7bee4d6201a22806a23c8deb3008a1bb0cfe |
| [NVIDIA SQL file](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Competitive-Programming-v2/blob/main/data/text_to_sql.jsonl) | Only MySQL records from the SQL file | ac78e380564369023cecdbdee77d54bdeb561f70 |
| [LogicCat](https://github.com/Ffunkytao/LogicCat/tree/main/MySQL) | Official train, emphasizing simpler SQL, dev/test preserved | 8f0849a3c57fa57f7667e04b17ea1b45ebd80513 |
| [DataFramer](https://huggingface.co/datasets/dataframer/text_to_sql) | Official test-only release, kept external | beff2e9175a9607610e98bdd72a635a6f9f8d148 |
| [BIRD Mini-Dev](https://huggingface.co/datasets/birdsql/bird_mini_dev) | Latest published MySQL evaluation, never training | 5b256b5a9c17478f06ed6912612e9a14d17065c8 |

The DataFramer collection target originally assumed a training split. Its
published configuration identifies all 500 rows as test. The train-only source
rule therefore keeps them external. They can still receive the 100-case quality
audit. Other validated training sources fill the resulting quota shortfall.
Historical BIRD archives are excluded from the latest external evaluation.

## Pipeline and validation assumptions

1. Preserve original downloads and hashes. NVIDIA downloads only its SQL file.
2. Scan source records to select a deterministic min-hash candidate pool before
   parsing. Initial limits are 3,500 SpiderMan, 3,000 NVIDIA and 600 LogicCat.
   Preserve source extraction/dialect counts and official evaluation records.
3. Parse MySQL schema and one read-only query, rejecting unsupported dialect
   syntax and unsafe operations. Resolve aliases, CTEs, derived/correlated queries
   and qualified column references with SQLGlot's scope-aware qualifier.
4. Index available historical Gretel source train/test records, which also cover
   the original tasks later relabeled by Qwen. Deduplicate new candidates and
   known evaluation tasks. Record both removal reasons and coverage limitations.
5. Draw up to 100 deterministic, uniform cases per surviving source for semantic
   audit. This estimates quality after static/overlap filtering, not raw-source
   quality. Never label unsampled rows semantically reviewed.
6. Execute candidate reference queries where the source provides populated data.
   Reuse the existing isolated, no-network MySQL8.4.13 server and SELECT-only
   reader. Load source CSV/INSERT fixtures only, with no database synthesis or
   SQLite conversion. For the provided CSV format, empty fields become SQL NULL.
   Database qualifiers are remapped only in the isolated execution copy.
7. Qwen2.5-Coder-32B-Instruct supplies structured semantic verdicts on the small
   audit. DeepSeek-Coder-V2-Lite-Instruct reviews uncertain cases and a random
   10% of accepted cases from each source. The families differ, but agreement
   remains fallible and reported confidence is uncalibrated.
8. Quarantine known execution/semantic failures and persistently uncertain audit
   cases. Assign a schema family globally to train or validation before selecting
   source/difficulty quotas. Write reviewable JSONL, reports and a completion
   manifest. Stop for review when source quality issues are found.

SQLGlot's parser can accept some syntax that a MySQL server rejects. Static pass,
execution pass and semantic judgments are separate metadata fields. Original SQL
is preserved. Query execution success alone does not establish correctness.

Execution submits original query and DDL text, with only database qualifiers
redirected by token offsets. AST serialization is reserved for fingerprints,
never used to repair a reference before testing it. References have a five-second
execution limit and a 100,000-row result limit. Timeouts and fixture-loading
failures are explicit quarantine reasons rather than semantic-incorrect labels.

Schema fingerprints use table names, column names and types independent of
ordering. Query fingerprints preserve string literal case. The same exact query
in the same schema identifies repeated verification tasks, including paraphrases.
Common query patterns across unrelated schemas are retained. Similar questions
with distinct constraints are retained. Identical questions/schema with different
reference queries are quarantined as conflicting annotations. Schema-renamed
paraphrases can remain, and the report explicitly limits near-duplicate coverage.

The current workspace's historical pretraining volume contains checkpoints but
not its complete SynSQL/StarCoder documents or manifests. Pretraining overlap is
not certified. SpiderMan derives from Spider, which may already occur in SynSQL.
This limitation must be resolved or accepted before claiming a novel RL corpus.

## Reproducibility, costs and overnight execution

Local tooling uses the project's Python3.13.15 environment. CPU workers reuse
the existing uv-locked dependencies. GPU inference reuses the project's separate
Python3.12/CUDA12.8.1 image, vLLM0.11.0 and Transformers4.57.6. The MySQL image is
the existing MySQL8.4.13 container. Student training dependencies remain unchanged.

No model API key is needed. Downloading DataFramer requires a read-capable
HF_TOKEN from an account granted access, stored in Modal's huggingface-secret.
Never put credentials in commands, logs, repository files or chat.

Primary weights are pinned at 381fc969f78efac66bc87ff7ddeadb7e73c218a7.
Secondary weights are pinned at e434a23f91ba5b4923cf6c9d9a238eb4a08e3a11.
Weights download on CPU. Primary inference uses one H100, secondary one L40S,
sequentially. Each GPU function has a one-hour timeout and an internal audit
time allowance. The primary stage rejects more than 100 audit cases/source.
These bounds limit compute, but are not a billing-provider dollar cap. Actual
GPU stage time, input/output tokens and zero external-API cost are recorded.

```sh
modal run --detach --profile ansh251 --env main \
  -m RL.data_preparation.launch::run
```

One remote coordinator owns the entire workflow, so a local disconnect does not
prevent subsequent stages from starting. Downloads, static preparation, execution
and model verdicts are cached. Verdict caches bind the model, prompt and request
identities. Rerun the same command to resume after an infrastructure failure.
Unexpected failures may still require a code fix. A successful launch is not a
guarantee of overnight completion or semantic perfection.

Outputs live on ansh251/main volume sqlgen-sft-data under
`/rl_data/rl-mysql-20261226-v1/` (mounted at `/vol/rl_data/...`).

```text
raw/                         original pinned source bytes
sources.json                 revisions, hashes and access status
official/sources.jsonl        original official dev/test records
external_eval/               latest BIRD MySQL evaluation records
historical-overlap.json       historical coverage and limitations
prepared/candidates.jsonl     statically valid deduplicated candidates
audit/examples.jsonl          up to 100 per available source
audit/{primary,secondary}/    cached per-example structured verdicts
audit/*-summary.json          model identities, counts, tokens and durations
execution/                   per-example real MySQL metadata
rejected/                    static and overlap rejections with source records
quarantined.jsonl             known execution or semantic audit failures
train.jsonl                  proposed training split with validation metadata
validation.jsonl             disjoint schema families with metadata
report.json                  distributions, source audit and limitations
Takeaways.md                 analytical report for review
completion.json              output hashes and review status
pipeline-status.json         current stage or a failure receipt
pipeline-events.jsonl        durable stage transitions
```

The final status is prepared_for_review. Any remaining unsampled examples have
semantic_status=not_reviewed. No RL training or bulk semantic judging starts.
