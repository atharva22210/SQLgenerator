# WikiSQL and Verified SQL Rewards profiling pilot

## Question

Can either source supply new executable SQL prompts on which the original SFT-1 checkpoint produces a mix of correct and incorrect answers?

## Prediction

Unmeasured before the run. WikiSQL should have smaller schemas and simpler reference SQL. Verified SQL Rewards should exercise a wider range of joins and aggregates. Greedy accuracy and mixed rewards can move independently because they measure different decoding behavior.

## Controlled settings

- The baseline is the original SFT-1 run at 8,000,025 input tokens. Historical sampler replay checks the three per-bucket counters at every archived optimizer update. The comparison uses the saved prompt token boundaries and SQL training targets, weighted by actual presentations. Abstention records participate in replay and are excluded from the SQL distribution.
- WikiSQL uses the official training split and original populated SQLite tables. Candidate order is deterministic across aggregate/filter strata, with one prompt per source table. Human-readable columns map to the original positional columns, and the exact SQLite fixture supplies the reference rows. [WikiSQL revision](https://github.com/salesforce/WikiSQL/tree/cffb423077756d04c1bac5bcd45167c86903fbcb)
- Verified SQL Rewards uses database instances from public JSONL byte ranges. The selected Parquet files supply every imported row in their original column order. DuckDB gold SQL is translated to MySQL and its native gold result must agree with the declared scalar and rounding. [Verified SQL Rewards revision](https://huggingface.co/datasets/rasinmuhammed/verified-sql-rewards/tree/1be1890cd09b4563deafd177f69c8529502e32d0)
- Screen at most 100 candidates per source. The overlap check compares source IDs, normalized question strings, literal templates, and word-trigram Jaccard similarity of at least 0.80 with at least four shared trigrams. Verified SQL Rewards also contributes its original pre-paraphrase text.
- Screened candidates must pass all six existing JEV aspects, the shared native read-only MySQL verifier, upstream result parity, and the existing targeted mutation gate. JEV receives explicitly partial row excerpts and the source answer. MySQL receives the full supplied fixture with nulls and duplicates preserved.
- Profile at most 64 accepted prompts per source. Original SFT-1 SHA-256 is expected to be `bc484093a142eb2ec6fcefff2766afcfbb746f593a1383cfc8730e64a508d4ff`. Use the original tokenizer and zero-thinking role encoding. The original SFT-1 comparison retains its as-trained prompt budgets and serialization. Run one greedy completion and eight independent samples per prompt with temperature 1, top-p 1, no top-k cap, and a 1,536-token completion cap within the model context.
- Parseability counts extractable single MySQL queries. Greedy accuracy uses one independently decoded completion. Pass@k uses the unbiased estimate over eight samples. Mixed groups contain one to seven correct samples. Execution results with unavailable rewards are excluded from the corresponding accuracy or pass@k denominators.

## Measured results

The local acquisition produced 237 WikiSQL candidates with 237 populated fixtures and 621 Verified SQL Rewards candidates from six populated database instances. The archive and initial converted candidate SHA-256 digests are recorded below. The screened Verified SQL Rewards snapshot records the eight subsequent alias corrections.

| Input | SHA-256 |
| --- | --- |
| WikiSQL archive | `755c728ab188e364575705c8641f3fafd86fb089cb8b08e8c03f01832aae0881` |
| WikiSQL converted records | `d7c9c568fbfecf1e5f00df95c95dc09bc90161afb97cb85ffdd87fedd116040a` |
| Verified SQL Rewards converted records | `f23dd39acb824bf9765a0f00dc93035a212780df028dccfa9b14c5c0cf324c20` |

The comparison replays **45,758 SQL presentations** across **44,448 distinct encoded variants** from the original SFT-1 run. All 244 update boundaries and bucket counters matched. The overlap scan covered **1,300 files**, including 1,226 manifest-referenced training files, and inspected 21 manifests. It searched 914,814 distinct historical texts and found zero matches for either candidate source under the configured rules. The completed pass explicitly includes the SFT-2 adaptation/replay and SFT-3 easy/medium/replay JSON pools. It reported zero unresolved files.

| Measure | Actual SFT-1 SQL presentations | WikiSQL screened | Verified SQL Rewards screened |
| --- | ---: | ---: | ---: |
| Prompts | 45,758 | 100 | 100 |
| Tables, median / p90 | 1 / 2 | 1 / 1 | 3 / 4 |
| Columns, median / p90 | 4 / 6 | 6 / 9 | 11 / 15 |
| Schema tokens, median / p90 | 25 / 42 | 117 / 171.6 | 191 / 233 |
| Prompt tokens, median / p90 | 71 / 90 | 161.5 / 215.5 | 254.5 / 291.2 |
| Aggregate | 81.10% | 67.00% | 100.00% |
| WHERE filter | 74.82% | 63.00% | 100.00% |
| JOIN | 14.55% | 0.00% | 23.00% |
| GROUP BY | 32.39% | 0.00% | 30.00% |
| HAVING | 1.15% | 0.00% | 0.00% |
| Subquery | 4.82% | 0.00% | 36.00% |
| CTE | 5.96% | 0.00% | 22.00% |
| Window | 0.52% | 0.00% | 14.00% |
| Set operation | 1.01% | 0.00% | 0.00% |
| ORDER BY | 11.43% | 0.00% | 14.00% |
| LIMIT | 6.75% | 0.00% | 6.00% |

Operation shares overlap because one SQL query can contain several clauses.

### Validation

| Gate | WikiSQL | Verified SQL Rewards |
| --- | ---: | ---: |
| Screened | 100 | 100 |
| All gates passed | 63 | 70 |
| Acceptance rate | 63% | 70% |
| Native reference available and source result matched | 100 | 86 |
| Available references that failed fixture-strength check | 6 | 0 |
| Real fixture rows supplied to MySQL | 2,017 across 100 tables | 147,972 across 19 tables |

Verified SQL Rewards had eight translated references rejected by MySQL's strict grouping rules and six with hidden outer ordering keys that the existing comparer cannot verify. Adding required derived-table aliases to the same eight queries exposed the strict grouping errors. The rescreen retained 70 accepted prompts and did not change the 64-prompt profile panel. JEV proxy decisions and native failures can overlap.

### Original SFT-1 profile

Both inference calls read the checksum-verified export and passed its native greedy parity check. The initial GPU app failed to import part of the CPU runner. Splitting the GPU entry point into its own module recovered the inference runs.

| Measure | WikiSQL | Verified SQL Rewards |
| --- | ---: | ---: |
| Profiled prompts with full rewards | 63 | 64 |
| Sampled completions | 504 | 512 |
| Sampled SQL parseability | 14.09% | 12.70% |
| Greedy SQL parseability | 30.16% | 57.81% |
| Greedy accuracy | 4.76% | 0.00% |
| Pass@1 | 0.40% | 0.39% |
| Pass@4 | 1.59% | 1.56% |
| Pass@8 | 3.17% | 3.13% |
| Mixed groups | 2 (3.17%) | 2 (3.13%) |
| All-correct groups | 0 | 0 |
| All-incorrect groups | 61 | 62 |

SQL parser errors accounted for 371 WikiSQL samples and 358 Verified SQL Rewards samples. The completion cap stopped 7 WikiSQL samples and 2 Verified SQL Rewards samples. Thinking tags appeared in 3 and 0 samples despite the zero-budget instruction.

The pilot finished in about 23 minutes, inside the 30-minute budget. Training stayed idle. The offline test suite ran 493 tests with one skip.

## Explanation

The schema-width prediction held for the two external sources. Both external prompt sets were longer than the prompts SFT-1 actually saw. WikiSQL used single-table queries, yet its median encoded schema was 117 tokens versus 25 in SFT-1. Longer natural headers and the explicit MySQL text-type clauses contribute to that gap. Verified SQL Rewards has a much higher subquery and window share than SFT-1 in this stratified cohort. Each mixed group had exactly one correct sample out of eight. Syntax errors dominated both sampling runs. The gap between native screening and rollout accuracy shows that valid, discriminating fixtures alone offered little evidence about what SFT-1 could generate. Prompt serialization is one plausible factor to test next.

## Limitations

Verified SQL Rewards coverage is one instance per sampled family and covers six of the seven published families. WikiSQL uses a deliberately stratified sample from the training split. The screening rates describe the sampled candidates and have limited statistical precision. The lexical overlap check can miss paraphrases. Mutation sensitivity is evidence about the supplied data, with finite coverage of incorrect SQL variants. Training-manifest coverage is limited to the mounted inventory. No conclusions about exposure through pretraining or external datasets follow from this scan. The sampled Verified SQL Rewards results share six databases and have correlated question templates.

## Next experiment

Test a shorter schema serialization against the current serialization using the same accepted prompts, original checkpoint, MySQL fixtures, and decoding settings. Measure whether parseability and the mixed-reward fraction improve before choosing an RL dataset.

## Reproduction

Prepare source inputs with `python -m RL.external_source_profile.sources RAW_INPUT_DIR BUNDLE_DIR`. The raw directory contains the WikiSQL training JSONL files and SQLite database under `data/`, Verified SQL Rewards JSONL range files named `verified-*.jsonl`, and their matching tables under `databases/<instance>/tables/`. The sampled byte range starts were 0, 10, 25, 40, 55, 70, 85 and 99 MiB. The 0 MiB range was 2 MiB. Each other range was 768 KiB.

Place the bundle under `$SQLGEN_EXTERNAL_INPUT_DIR/bundle`. Extract `training/token_mixture.py` as `token_mixture.py` and `SFT/sql_finetuning/token_share/data.py` as `token_share_data.py` from historical commit `5be8c54` into the same input directory. Run `modal run --profile rl-exp --env main -m RL.external_source_profile.run --deadline DEADLINE_EPOCH`. The run uses the existing `typesafe-jev` Modal secret, MySQL 8.4.13 and vLLM 0.11.0. Candidate panels, screen reports, raw/scored rollouts, parity evidence, and both overlap scans are written under `sqlgen-sft-data:/rl_experiments/external-source-profile-20261229-v1/`.

[WikiSQL inference run](https://modal.com/apps/rl-exp/main/ap-O7sQml2YZl2hAV0yN65exo) · [Verified SQL Rewards inference run](https://modal.com/apps/rl-exp/main/ap-aw2liGmvCcGJty2NTPXNqN) · [Completed overlap run](https://modal.com/apps/rl-exp/main/ap-YIY8VuIqtXPJzxBZxqWSne)
