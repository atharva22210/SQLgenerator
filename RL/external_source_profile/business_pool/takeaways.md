# Gretel and Shop SQL RL sample pool

## Question

Can the trainer select the source mix and thinking budgets from the verified Gretel and Shop SQL samples at run time?

## Prediction

Keeping source and example identities in the dataset lets the trainer change sampling policy without repacking prompts or duplicating rows. Training performance under any selected mix is unmeasured.

## Controlled settings

The pool preserves the verified business rows and their existing train and validation assignments. Each example has the four original SFT-1 prompt variants with reasoning budgets of 0, 55, 79, and 512 tokens. Native MySQL fixtures and typed reference caches retain the same content and identities.

## Measured results

| Source | Unique training examples | Validation examples |
| --- | ---: | ---: |
| Unused execution-filtered Gretel | 1,200 | 167 |
| Shop SQL | 281 | 83 |
| Total | 1,481 | 250 |

The pool has 1,389 populated MySQL fixtures and 1,731 typed reference caches.

### Original SFT-1 Goldilocks profile

The preparation run screened 6,231 candidates with JEV semantic review, native MySQL execution, and fixture-strength checks. The release contains the 1,481 training rows and 250 validation rows shown above. Historical overlap screening checked 2,395 files and excluded 251 historical matches and 155 within-pool duplicates.

The original SFT-1 checkpoint evaluated a panel of 128 training prompts, comprising 77 Gretel and 51 Shop SQL prompts, and all 250 validation prompts, comprising 167 Gretel and 83 Shop SQL prompts. At each budget it generated one greedy response and eight independent rollouts at temperature 1. We processed all 1,512 prompt–budget groups from the saved responses. Three groups had an unavailable sampled reward, leaving 1,509 complete reward vectors.

Pass@k estimates the probability of at least one successful native-MySQL execution match among k sampled responses. A group has mixed rewards when one to seven of its eight rollouts are correct. Both metrics use only groups with all eight rewards available. Greedy accuracy uses the separate greedy responses with available rewards. SQL parseability uses all generated rollouts. The checkpoint results provide an evaluation baseline for later training runs.

#### Training panel

| Budget | Source | Complete groups | Greedy | Pass@1 | Pass@4 | Pass@8 | Mixed rewards | SQL parseability |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | Overall | 128/128 | 37.5% | 25.6% | 44.4% | 52.3% | 62/128 (48.4%) | 83.0% |
| zero | Gretel | 77/77 | 49.4% | 35.9% | 58.6% | 67.5% | 47/77 (61.0%) | 90.3% |
| zero | Shop SQL | 51/51 | 19.6% | 10.0% | 23.1% | 29.4% | 15/51 (29.4%) | 72.1% |
| low | Overall | 128/128 | 35.2% | 26.7% | 45.2% | 53.1% | 63/128 (49.2%) | 87.6% |
| low | Gretel | 77/77 | 45.5% | 35.2% | 57.3% | 63.6% | 44/77 (57.1%) | 91.9% |
| low | Shop SQL | 51/51 | 19.6% | 13.7% | 27.0% | 37.3% | 19/51 (37.3%) | 81.1% |
| medium | Overall | 126/128 | 33.6% | 23.6% | 45.3% | 54.8% | 67/126 (53.2%) | 85.6% |
| medium | Gretel | 77/77 | 49.4% | 32.0% | 56.2% | 64.9% | 48/77 (62.3%) | 89.8% |
| medium | Shop SQL | 49/51 | 9.8% | 10.5% | 28.0% | 38.8% | 19/49 (38.8%) | 79.4% |
| high | Overall | 128/128 | 31.2% | 25.1% | 45.2% | 53.9% | 64/128 (50.0%) | 83.7% |
| high | Gretel | 77/77 | 42.9% | 35.1% | 58.3% | 67.5% | 47/77 (61.0%) | 90.6% |
| high | Shop SQL | 51/51 | 13.7% | 10.0% | 25.4% | 33.3% | 17/51 (33.3%) | 73.3% |

#### Held-out validation

| Budget | Source | Complete groups | Greedy | Pass@1 | Pass@4 | Pass@8 | Mixed rewards | SQL parseability |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | Overall | 250/250 | 40.0% | 26.2% | 42.6% | 50.0% | 113/250 (45.2%) | 81.3% |
| zero | Gretel | 167/167 | 56.3% | 37.0% | 59.2% | 68.3% | 103/167 (61.7%) | 89.7% |
| zero | Shop SQL | 83/83 | 7.2% | 4.4% | 9.2% | 13.3% | 10/83 (12.0%) | 64.3% |
| low | Overall | 250/250 | 43.6% | 27.1% | 45.0% | 51.2% | 115/250 (46.0%) | 85.5% |
| low | Gretel | 167/167 | 59.3% | 38.5% | 62.1% | 69.5% | 103/167 (61.7%) | 90.8% |
| low | Shop SQL | 83/83 | 12.0% | 4.1% | 10.8% | 14.5% | 12/83 (14.5%) | 74.8% |
| medium | Overall | 250/250 | 38.0% | 24.8% | 43.4% | 49.2% | 117/250 (46.8%) | 82.8% |
| medium | Gretel | 167/167 | 52.1% | 35.3% | 59.9% | 66.5% | 105/167 (62.9%) | 88.5% |
| medium | Shop SQL | 83/83 | 9.6% | 3.5% | 10.2% | 14.5% | 12/83 (14.5%) | 71.5% |
| high | Overall | 249/250 | 38.0% | 23.3% | 43.1% | 50.6% | 123/249 (49.4%) | 82.2% |
| high | Gretel | 167/167 | 51.5% | 33.1% | 59.2% | 68.3% | 111/167 (66.5%) | 89.1% |
| high | Shop SQL | 82/83 | 10.8% | 3.5% | 10.2% | 14.6% | 12/82 (14.6%) | 68.5% |

Gretel supplied more mixed-reward groups than Shop SQL at every budget. On validation, Gretel pass@8 ranged from **66.5% to 69.5%** and mixed rewards from **61.7% to 66.5%**. Shop SQL validation pass@8 ranged from **13.3% to 14.6%** and mixed rewards from **12.0% to 14.6%**. The low budget gave the highest overall validation greedy accuracy (**43.6%**). Full group histograms and response-token statistics are in `goldilocks-metrics.json` in the Modal pool.

### FINCH diagnostic

FINCH screening accepted 66 training examples and four validation examples. The bounded run scored all eight rollouts for 40 of 256 planned prompt–budget groups, covering 10 prompts per budget. One group was mixed (**2.5%** overall), so we kept FINCH separate from the pool.

| Budget | Complete groups | Greedy | Pass@1 | Pass@4 | Pass@8 | Mixed rewards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | 10 | 0.0% | 1.25% | 5.00% | 10.00% | 1/10 (10.0%) |
| low | 10 | 0.0% | 0.00% | 0.00% | 0.00% | 0/10 (0.0%) |
| medium | 10 | 20.0% | 0.00% | 0.00% | 0.00% | 0/10 (0.0%) |
| high | 10 | 10.0% | 0.00% | 0.00% | 0.00% | 0/10 (0.0%) |

## Explanation

The trainer chooses the source mix, budget selection, ordering, and any repeat draws in the run configuration. The dataset manifest lists unique row counts, available prompt variants, and file checksums. There is one row per example per split, with source labels for filtering.

## Limitations

Gretel shares an upstream source with the SFT corpus. Shop SQL uses one published database, with distinct question and SQL-template families across the pool's train and validation splits. The contamination audit documents the historical corpora checked and its matching rules.

## Next experiment

Record the selected source and budget policy in the training run configuration. Keep the existing validation and official held-out examples separate from training. No policy training ran in preparing this pool.

## Modal artifacts

Mount the private `sqlgen-sft-data` volume and use `/vol/rl_data/business-sample-pool-20261229-v1/`. Open `dataset-manifest.json` for the file map and integrity checks. Use `train.jsonl` for the training pool and `validation.jsonl` for held-out evaluation. Packed prompt binaries and indexes are named by split and budget. Each index offset counts uint32 tokens from the start of the binary.

The business experiments and their original profile settings are recorded in the [business takeaways](../final_business/Takeaways.md). [FINCH takeaways](../finch/Takeaways.md)
