# Deep/narrow shape and depth-adjusted learning rate

## Question and prediction

Does 13×384 improve final raw SQL loss over 6×512 at matched token exposure? Within the deep shape, does scaling Muon's peak by √(6/13) help? We expected lower throughput than 3×640 because each token traverses more sequential blocks. The direction of the final LR effect was open.

## Controlled settings

Both deep cases trained 34,160,384 parameters with 6 query heads, 3 KV heads, head dimension 64, MLP width 1056, and vocabulary logits divided by 0.75. Each used seed 1, depth-scaled initialization, QK normalization, 0.1 matrix decay, companion AdamW peak 0.0006, the same SQL40 corpus and 100/700/200-update warmup/stable/decay schedule. The two-update deep smoke passed first. Both full runs completed sequentially on an A10 and passed uploaded W&B scalar and chart checks. [Shape plan](README.md) · [Smoke](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-aspect-shapes/runs/0bb148d29c4043ff9d56c0661b047be4)

The initialization SHA-256 matched across both deep runs (8f43570bc06d7c5a8e9b4d13432129cdda021f9d202727c299377b9d01005d3b). Cumulative tokens, predicted-target counts and SQL token fractions matched at every update, totaling 17,397,384 SQL tokens out of 32,768,000 inputs per run.

## Measured results

| Shape | Muon peak LR | Final raw SQL | Final raw English | Training tokens/s | Peak reserved GiB |
|---|---:|---:|---:|---:|---:|
| 3×640 | 0.02 | 0.804737 | 4.676189 | 66,981 | 3.309 |
| 6×512 | 0.02 | 0.778605 | 4.617101 | 54,078 | 4.336 |
| 13×384 | 0.02 | 0.773093 | 4.611813 | 43,200 | 6.307 |
| 13×384 | 0.0135873 | 0.771876 | 4.611870 | 42,619 | 6.307 |

Checkpoints are in the sqlgen-data volume under `/checkpoints/pretraining_experiments/aspect_ratio/shape-sql40-v1/{deep-full,deep-discount-full}/latest.pt`. [Baseline calibration](takeaways.md) · [Wide comparison](wide_takeaways.md) · [Deep at 0.02](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-aspect-shapes/runs/57dafaec5e97499aa060c15b7b4fb67a) · [Deep at 0.0135873](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-aspect-shapes/runs/b7c58a73140747538a062ad2d4560f57)

## Explanation and limitations

At peak 0.02 the deep model lowered SQL loss by 0.00551 relative to the reference while processing about 20% fewer tokens per second. The discount trailed the full LR on SQL at updates 200, 400 and 600, led by 0.00735 at update 800, and retained a 0.00122 lead after cooldown. Final English loss differed by less than 0.00006. The changed ranking over training makes checkpoint selection consequential. With fixed decay coefficient, changing the LR also changes cumulative weight shrinkage. One seed leaves seed variability unknown. Shape comparisons include differences in parameter allocation and readout scaling and measure quality at equal tokens rather than equal wall time.

## Next experiment

Repeat the reference and deep runs at matched additional seeds before choosing a shape or carrying the depth discount to the larger model.
