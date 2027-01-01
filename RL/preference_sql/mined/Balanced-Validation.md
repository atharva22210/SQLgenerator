# Balanced frozen GRPO validation of the mined DPO checkpoint

## Question and controls

Evaluate the saved mined DPO step-15 checkpoint on every Shop SQL question from the frozen GRPO validation split and the same number of randomly selected Gretel questions. The frozen split has 83 unique Shop SQL questions and 167 unique Gretel questions. Each question has four thinking-budget variants. The balanced panel contains 166 distinct questions and 664 prompt groups.

Select 83 of the sorted Gretel example IDs using Python `Random(42)`, without access to their scores. Include all original prompt variants and archived generation seeds. Reuse 270 sampled Shop SQL prompt groups only after the checkpoint and original prompt manifest checksums match. Generate the remaining 394 prompt groups with eight rollouts at temperature 1. Run a separate temperature-0 greedy pass on all 664 groups. Native MySQL scores both modes using the frozen fixtures and the typed reference cache.

Compare sampled outputs to OPD step 8 on the same prompt seeds and to the archived GRPO update-120 baseline on its original rollout seeds. The archived GRPO update-120 greedy outputs support the greedy comparison. Use common groups with available verdicts in each comparison. No training runs as part of this validation.

[Modal balanced inference run](https://modal.com/apps/rl-exp/main/ap-LB6FlycLaHJx3RqAJQxrSD)

## Measured results

Greedy accuracy uses all 664 question-budget groups. The sampled comparison uses 661 groups with eight native verdicts for each checkpoint. Three Shop SQL groups had incomplete verdicts in at least one archive. A missing verdict contributes neither a success nor a failure.

| Source | Checkpoint | Greedy | Pass@1 | Pass@4 | Pass@8 |
| --- | --- | ---: | ---: | ---: | ---: |
| Both | GRPO step 120 | 38.10% | 30.30% | 44.48% | 49.92% |
| Both | OPD step 8 | — | 21.29% | 37.55% | 43.42% |
| Both | Mined DPO step 15 | 28.77% | 18.21% | 34.63% | 42.06% |
| Shop SQL | GRPO step 120 | 18.67% | 12.99% | 22.46% | 27.05% |
| Shop SQL | OPD step 8 | — | 7.94% | 17.12% | 21.88% |
| Shop SQL | Mined DPO step 15 | 9.94% | 6.38% | 14.23% | 19.15% |
| Gretel | GRPO step 120 | 57.53% | 47.44% | 66.31% | 72.59% |
| Gretel | OPD step 8 | — | 34.53% | 57.80% | 64.76% |
| Gretel | Mined DPO step 15 | 47.59% | 29.93% | 54.84% | 64.76% |

GRPO's saved outputs have complete verdicts. On all 664 groups, its sampled pass@1, pass@4 and pass@8 were 30.27%, 44.43% and 49.85%. On all 662 graded DPO groups, they were 18.18%, 34.57% and 41.99%. The report includes the source and budget breakdowns and counts for mixed and constant rewards.

## Interpretation and limits

Mined DPO step 15 dropped 3.08 percentage points in sampled pass@1 from its OPD initializer on the matched groups. Shop SQL dropped 1.56 points and Gretel dropped 4.59. Gretel pass@8 stayed at 64.76% while pass@1 fell. The number of groups with at least one correct answer stayed the same, while correct answers occurred less often across the eight attempts. This matches the development gate's warning about Gretel retention. This check measures transfer to an equal-source slice of the frozen holdout. It does not identify which training choices caused the decline. The GRPO scores use archived generation seeds. The OPD and DPO sampled comparison uses the same prompt seeds.

Raw scores are saved in the private Modal volume under `/sft/runs/sft1-step8-mined-preference-v1/targeted-v2/balanced-validation-v1/`. The local panel and metrics are in `artifacts/rl/sql-mined-preference/balanced-validation/`.
