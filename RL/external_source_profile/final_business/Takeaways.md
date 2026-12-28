# 60:40 Gretel and Shop SQL final dataset

## December 29 saved-rollout recovery

A second pass processed all 1,512 planned groups using stored responses. Three groups have an unavailable reward because of SQL parser errors. MySQL reported invalid input values for 58 generated responses, which contribute zero reward in the revised metrics. The updated full tables are in the frozen release's `goldilocks-metrics.json`. The following validation results supersede the partial tables below. [Recovery run](https://modal.com/apps/rl-exp/main/ap-idl14Xg2tPldnAnKs9JB9t)

| Budget | Greedy | Pass@1 | Pass@4 | Pass@8 | Mixed | Complete reward groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | 40.0% | 26.2% | 42.6% | 50.0% | 45.2% | 250/250 |
| low | 43.6% | 27.1% | 45.0% | 51.2% | 46.0% | 250/250 |
| medium | 38.0% | 24.8% | 43.4% | 49.2% | 46.8% | 250/250 |
| high | 38.0% | 23.3% | 43.1% | 50.6% | 49.4% | 249/250 |

## Question

Can the compact Gretel and Shop SQL pilot yield a contamination-screened, native MySQL dataset with a 60:40 prompt-group schedule and useful SFT-1 reward variation?

## Prediction

Unmeasured before this run. The compact pilot established stronger zero-budget reward variation on Gretel. The broader cohort includes projections and simple joins. Shop SQL may contribute fewer verified unique rows than its 800-example target, so the nominal sampling cycle may repeat some Shop prompts. Positive thinking budgets can change accuracy and truncation independently of the source mix.

## Controlled settings

- Target up to 1,200 unique Gretel training prompts, up to 800 unique Shop SQL training prompts, and 250 additional validation examples. Use a nominal 2,000-draw cycle in randomized blocks of three Gretel prompts and two Shop prompts. Shuffle each available source pool first. Draw any source's remaining quota with replacement and report those draws separately.
- Use the existing unused Gretel shortlist intersected with the publisher's execution-filtered release. Shop SQL uses its published training split. The original Shop calendar anchor remains in relative-date questions. Keep the official held-out source files separate. [Execution-filtered Gretel](https://huggingface.co/datasets/Emulated-Inc/text-to-sql-training-pool/tree/87fdf811af1e57d0532cb95705543c69c1272e0b) · [Shop SQL](https://huggingface.co/datasets/alexwengg/shop-sql-flint-distill/tree/d191279de83b5b43b26582699b7be303f6fa062b)
- Audit mounted historical train, validation, and test records, including the checkpoint's four budget buckets and Qwen variants. Quarantine unresolved examples. Keep Gretel database/schema groups and Shop question/SQL-template components disjoint. Preserve the source test artifacts separately from the frozen training and validation data.
- Screen supplied populated fixtures and read-only gold SQL via native MySQL, JEV, and targeted fixture-strength checks. Reuse identity-matched pilot judgments and typed caches. Shop candidates also have to preserve the source SQLite result after scoping and when executed in MySQL.
- Use the original SFT-1 checkpoint and its archived token ceilings `zero=0`, `low=55`, `medium=79`, and `high=512`. Use one independent greedy completion and eight temperature-1 rollouts per prompt and budget. Cap generation at 1,536 response tokens within context. Profile the same training prompts across budgets and keep the validation set independent of profiling outcomes.
- When a verifier result is unavailable, exclude the group from pass@k and reward-pattern denominators. Parseability and length statistics use generated responses. No policy training is part of this work.

## Measured results

Source staging produced 6,710 compact execution-filtered Gretel candidates and 915 Shop SQL candidates before the final historical scan. The Shop official validation and test files contain 62 and 124 records respectively. The completed audit checked **2,395 files** across **21 manifests** and **1,455,411 distinct historical texts**. It excluded 251 historical matches and 155 within-pool duplicates. All 767 known files in the original checkpoint's four SQL budget buckets were scanned. One chat analysis file stored a scalar message count rather than message text and needed a reader correction. The targeted recheck read 460,341 rows. The completed audit reports zero unresolved paths.

All 6,231 queued rows completed screening. A total of 3,159 passed the JEV, native, and fixture checks, including 2,793 Gretel and 366 Shop SQL candidates before final split assignment, targets, and template caps.

| Source | Unique training rows | Validation rows | Nominal draws | Repeat draws | Mean draws per unique row |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unused execution-filtered Gretel | 1,200 | 167 | 1,200 | 0 | 1.00 |
| Shop SQL | 281 | 83 | 800 | 519 (64.88%) | 2.85 |
| Total | 1,481 | 250 | 2,000 | 519 (25.95%) | |

The freeze verified 1,731 typed reference caches for 1,731 rows and preserved 1,389 populated fixtures. It verified all four prompt variants per row, database/schema disjointness for Gretel, question and SQL-template disjointness for Shop, and the exact 3:2 ratio in all 400 nominal blocks. The 1,481 training examples include 37 projections, 934 basic examples, and 510 moderate examples. They include 1,300 queries with filters, 1,260 with aggregations, 390 with grouping, 100 with joins, and 76 with ordering. Categories overlap for SQL operations. The median zero-budget prompt was 70 tokens for Gretel and 79 tokens for Shop SQL in both splits. Every Gretel training prompt used one table. Shop SQL used one table in 171 prompts, two in 89, and three in 21.

The packaging process timed out while scanning the full screening cache inventory. A retry used direct cache addresses and verified the selected cache checksums.

The checkpoint was the original SFT-1 checkpoint at 8,000,025 tokens. All twelve shards generated their assigned responses and passed the archived native-logit parity check. The training sample had 77 Gretel prompts and 51 Shop SQL prompts. All 250 validation prompts were generated at each budget. Generation produced 12,096 sampled responses and 1,512 greedy responses.

Native scoring processed 1,388/1,512 prompt–budget groups. Of these, 1,345 groups have all eight sampled rewards. An internal SQLGlot parser error interrupted initial scoring. A retry reused the saved responses and isolated persistent errors without changing SQL execution privileges. The last 124 groups lack a scoring artifact and are absent from the tables. A second retry stopped on a separate SQLGlot recursion-depth error. Unavailable sampled response counts are 45 for `mysql_unavailable_1525`, 3 for `sql_parser_internal_error`.

Pass@k and reward groups use only prompts with eight available rewards. Greedy accuracy uses available greedy rewards. Parseability and token statistics use responses from processed groups. An internal parser exception cannot establish parseability and contributes no parse success. MySQL 1525 is an invalid-value error. This run preserved the existing verifier’s unavailable classification. [MySQL server error reference](https://dev.mysql.com/doc/mysql-errors/8.0/en/server-error-reference.html)

### Train profile

| Budget | Source | Reward-complete / planned | Greedy | Pass@1 | Pass@4 | Pass@8 | Mixed | Constant (all correct / all incorrect) | SQL parses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | Overall | 113/128 | 38.5% | 26.0% | 44.3% | 51.3% | 53 (46.9%) | 60 (5/55) | 82.3% |
| zero | Gretel | 70/77 | 50.0% | 35.9% | 57.4% | 64.3% | 40 (57.1%) | 30 (5/25) | 89.5% |
| zero | Shop SQL | 43/51 | 21.3% | 9.9% | 22.9% | 30.2% | 13 (30.2%) | 30 (0/30) | 71.9% |
| low | Overall | 111/128 | 34.7% | 25.6% | 43.9% | 52.3% | 53 (47.7%) | 58 (5/53) | 87.2% |
| low | Gretel | 70/77 | 45.7% | 35.5% | 57.7% | 64.3% | 40 (57.1%) | 30 (5/25) | 91.6% |
| low | Shop SQL | 41/51 | 18.8% | 8.5% | 20.2% | 31.7% | 13 (31.7%) | 28 (0/28) | 80.7% |
| medium | Overall | 110/128 | 34.7% | 24.2% | 45.1% | 53.6% | 57 (51.8%) | 53 (2/51) | 84.7% |
| medium | Gretel | 70/77 | 51.4% | 32.7% | 56.3% | 64.3% | 43 (61.4%) | 27 (2/25) | 89.3% |
| medium | Shop SQL | 40/51 | 10.4% | 9.4% | 25.4% | 35.0% | 14 (35.0%) | 26 (0/26) | 78.1% |
| high | Overall | 115/128 | 30.8% | 25.4% | 45.4% | 54.8% | 58 (50.4%) | 57 (5/52) | 83.5% |
| high | Gretel | 69/77 | 42.9% | 35.5% | 58.2% | 68.1% | 42 (60.9%) | 27 (5/22) | 90.4% |
| high | Shop SQL | 46/51 | 12.8% | 10.3% | 26.1% | 34.8% | 16 (34.8%) | 30 (0/30) | 73.4% |

Reasoning and response token counts are median / p90.

| Budget | Source | Sample reasoning | Sample response | Sample truncated | Greedy reasoning | Greedy response | Greedy truncated |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | Overall | 0 / 0.0 | 39 / 94.7 | 0.11% | 0 / 0.0 | 38.5 / 79.8 | 2.54% |
| zero | Gretel | 0 / 0.0 | 37 / 52.0 | 0.18% | 0 / 0.0 | 36 / 52.2 | 1.43% |
| zero | Shop SQL | 0 / 0.0 | 49 / 139.0 | 0.00% | 0 / 0.0 | 45 / 112.5 | 4.17% |
| low | Overall | 46 / 64.7 | 93 / 135.7 | 0.11% | 44 / 60.0 | 89 / 120.9 | 0.85% |
| low | Gretel | 45 / 60.0 | 90 / 115.1 | 0.00% | 44.5 / 56.2 | 85.5 / 107.1 | 0.00% |
| low | Shop SQL | 47 / 71.0 | 100 / 162.7 | 0.26% | 44 / 65.6 | 94 / 164.4 | 2.08% |
| medium | Overall | 70 / 88.0 | 121 / 163.0 | 0.00% | 67 / 80.0 | 116.5 / 146.6 | 0.85% |
| medium | Gretel | 69 / 84.0 | 117 / 142.1 | 0.00% | 68 / 80.3 | 115.5 / 133.2 | 1.43% |
| medium | Shop SQL | 71 / 91.0 | 133 / 182.4 | 0.00% | 67 / 79.3 | 119 / 173.2 | 0.00% |
| high | Overall | 90 / 127.7 | 144 / 205.0 | 0.21% | 88 / 114.9 | 136 / 186.6 | 1.69% |
| high | Gretel | 87 / 115.1 | 136 / 171.1 | 0.18% | 84.5 / 98.2 | 131 / 151.0 | 1.43% |
| high | Shop SQL | 97 / 137.7 | 163 / 235.0 | 0.26% | 99 / 125.6 | 153.5 / 207.9 | 2.08% |

### Validation profile

| Budget | Source | Reward-complete / planned | Greedy | Pass@1 | Pass@4 | Pass@8 | Mixed | Constant (all correct / all incorrect) | SQL parses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | Overall | 227/250 | 41.3% | 26.5% | 42.9% | 50.2% | 102 (44.9%) | 125 (12/113) | 81.4% |
| zero | Gretel | 153/167 | 56.9% | 37.1% | 59.1% | 68.0% | 93 (60.8%) | 60 (11/49) | 90.0% |
| zero | Shop SQL | 74/83 | 8.3% | 4.6% | 9.3% | 13.5% | 9 (12.2%) | 65 (1/64) | 64.1% |
| low | Overall | 226/250 | 44.9% | 28.2% | 46.1% | 52.2% | 105 (46.5%) | 121 (13/108) | 86.0% |
| low | Gretel | 153/167 | 60.1% | 39.7% | 62.8% | 69.9% | 94 (61.4%) | 59 (13/46) | 91.4% |
| low | Shop SQL | 73/83 | 13.5% | 4.1% | 11.0% | 15.1% | 11 (15.1%) | 62 (0/62) | 75.0% |
| medium | Overall | 222/250 | 38.6% | 25.5% | 43.8% | 49.5% | 104 (46.8%) | 118 (6/112) | 83.5% |
| medium | Gretel | 151/167 | 52.3% | 36.2% | 60.5% | 66.9% | 95 (62.9%) | 56 (6/50) | 89.5% |
| medium | Shop SQL | 71/83 | 10.7% | 2.8% | 8.4% | 12.7% | 9 (12.7%) | 62 (0/62) | 71.5% |
| high | Overall | 221/250 | 39.4% | 24.5% | 44.6% | 52.0% | 113 (51.1%) | 108 (2/106) | 82.8% |
| high | Gretel | 152/167 | 52.3% | 34.1% | 60.2% | 69.1% | 103 (67.8%) | 49 (2/47) | 89.6% |
| high | Shop SQL | 69/83 | 12.3% | 3.4% | 10.0% | 14.5% | 10 (14.5%) | 59 (0/59) | 68.9% |

Reasoning and response token counts are median / p90.

| Budget | Source | Sample reasoning | Sample response | Sample truncated | Greedy reasoning | Greedy response | Greedy truncated |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | Overall | 0 / 0.0 | 39 / 102.0 | 0.00% | 0 / 0.0 | 38 / 97.0 | 1.31% |
| zero | Gretel | 0 / 0.0 | 36 / 57.7 | 0.00% | 0 / 0.0 | 36 / 48.0 | 0.65% |
| zero | Shop SQL | 0 / 0.0 | 52 / 146.3 | 0.00% | 0 / 0.0 | 49.5 / 128.0 | 2.63% |
| low | Overall | 46 / 63.0 | 93 / 136.0 | 0.00% | 46 / 61.0 | 91 / 128.4 | 0.00% |
| low | Gretel | 44 / 60.0 | 89 / 115.0 | 0.00% | 43 / 57.0 | 88 / 109.8 | 0.00% |
| low | Shop SQL | 49 / 68.3 | 108 / 171.0 | 0.00% | 50 / 66.0 | 107 / 160.0 | 0.00% |
| medium | Overall | 70 / 87.0 | 122 / 162.0 | 0.05% | 69 / 82.2 | 117 / 147.0 | 0.87% |
| medium | Gretel | 69 / 84.7 | 117 / 141.0 | 0.00% | 69 / 82.0 | 115 / 134.8 | 0.65% |
| medium | Shop SQL | 73 / 93.0 | 138 / 192.0 | 0.16% | 68.5 / 84.0 | 131 / 169.5 | 1.32% |
| high | Overall | 89 / 127.0 | 142 / 207.0 | 0.00% | 88 / 110.2 | 138 / 173.2 | 1.31% |
| high | Gretel | 87 / 117.0 | 137 / 175.0 | 0.00% | 85 / 101.0 | 132 / 153.0 | 0.65% |
| high | Shop SQL | 97 / 147.0 | 169 / 245.3 | 0.00% | 97 / 115.0 | 157 / 201.5 | 2.63% |

## Explanation

Gretel had stronger validation coverage across all four budgets. Its pass@8 ranged from 66.9% to 69.9% compared with 12.7% to 15.1% for Shop SQL. Shop SQL validation mixed-reward groups accounted for 12.2% to 15.1% of fully scored groups. The `low` budget had the highest measured overall validation greedy accuracy at 44.9%. The ranking is descriptive and comes from one checkpoint and one frozen panel.

## Limitations

Gretel shares its upstream source with SFT training. Shop validation is question and template disjoint within a single published database. The historical overlap procedure covers mounted artifacts and its stated similarity thresholds. It cannot establish global corpus independence. Shop repeat rates apply to the fixed sampling cycle and describe draws beyond the first occurrence of each unique example.

## Next experiment

No policy training ran. A subsequent GRPO experiment can test dynamic sampling up to 24 rollouts, with source-specific reward and repetition monitoring. These observations come from the requested eight-rollout profile.

## Artifacts

The frozen dataset is under `sqlgen-sft-data:/rl_data/business-60-40-20261229-v1/frozen/`. It contains both JSONL splits, packed prompts and indexes, difficulty bins, sampling manifest, populated fixtures, verified typed caches, capability manifest, contamination audit, official splits, and the baseline and Goldilocks metrics. Screening evidence and raw profiling responses are retained beside the frozen release. [Original SFT-1 generation run](https://modal.com/apps/rl-exp/main/ap-P16LSyCTeHQiCn56zI1bd8)
