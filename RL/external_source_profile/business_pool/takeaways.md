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

The pool has 1,389 populated MySQL fixtures and 1,731 typed reference caches. The original SFT-1 business profile processed 1,512 prompt–budget groups from saved rollouts and obtained all eight rewards for 1,509 groups. The profile describes the original evaluation panel. It does not measure the outcome of training with any source weights.

FINCH remains a separate diagnostic. Its screening accepted 66 training examples and four validation examples. The bounded SFT-1 run scored 40 prompt–budget groups and found one mixed-reward group. The partial signal did not support extending this pool.

## Explanation

The trainer chooses the source mix, budget selection, ordering, and any repeat draws in the run configuration. The dataset manifest lists unique row counts, available prompt variants, and file checksums. There is one row per example per split, with source labels for filtering.

## Limitations

Gretel shares an upstream source with the SFT corpus. Shop SQL uses one published database, with distinct question and SQL-template families across the pool's train and validation splits. The contamination audit documents the historical corpora checked and its matching rules.

## Next experiment

Record the selected source and budget policy in the training run configuration. Keep the existing validation and official held-out examples separate from training. No policy training ran in preparing this pool.

## Modal artifacts

Mount the private `sqlgen-sft-data` volume and use `/vol/rl_data/business-sample-pool-20261229-v1/`. Open `dataset-manifest.json` for the file map and integrity checks. Use `train.jsonl` for the training pool and `validation.jsonl` for held-out evaluation. Packed prompt binaries and indexes are named by split and budget. Each index offset counts uint32 tokens from the start of the binary.

The business experiments and their original profile settings are recorded in the [business takeaways](../final_business/Takeaways.md). [FINCH takeaways](../finch/Takeaways.md)
