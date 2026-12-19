# How many questions reached training?

## Question and prediction

Did any full distillation run train on every SQL question? A token limit can
stop a run before the sampler finishes its first pass. Repeated attempts on
one question can also make generation counts look deceptively large.

## Controlled settings

Count SQL source IDs once across budgets. The published train split has
39,755 sources and 79,413 rows (39,754 zero, 13,341 low, 13,208 medium,
13,110 high). [Audit code](diagnostics.py) replays the deterministic
samplers and checks recorded budget counts where available.
[Saved counts and paired outcomes](sqlgen-coverage.json) cover the main runs.

## Measured results

| Training run | Draws including repeats | Distinct SQL questions |
|---|---:|---:|
| Qwen common teacher off-policy 2M | 10,356 | 9,824 |
| Qwen on-policy forward 2M | 12,304 | 11,548 |
| Qwen on-policy reverse 2M | 12,848 | 12,029 |
| Verified cross-entropy 2M | 12,068 | 12,068 |
| Verified fixed forward KL 2M | 12,068 | 12,068 |
| Wider pruned on-policy forward KL 2M | 10,944 | 10,944 |

The [pass@3 collector](../self_distillation/FixedForwardTakeaways.md)
selected 32,768 candidates, then attempted 22,528 before crossing its
2.1M verified-token target. Across 45,704 generations, attempts one,
two and three added 9,865, 2,150 and 1,035 verified answers. That left
13,050 answers containing 2,162,404 input tokens. Both fixed runs stopped
at 2,000,097 tokens, leaving 982 verified answers unused per run.

## Explanation and limitations

The on-policy screen capped changed prompts at 256 per budget. Keeping that
cap for the matched 2M comparison gave 10.75 draws per question on average.
The cap was a design choice. Neither KL nor GPU memory requires it.
The Qwen four-budget sampler could draw from the full pool. Its token limit
still restricted coverage. Counts are per stage, so adding rows would
double-count questions shared across stages. Smoke tests and hint evaluations
are separate from training runs.

## Historical checks and restricted pools

The early Qwen run and GOLD used different data mixtures. The 250K
screens used smaller token budgets. The first 2M pruned run retained
the pilot cap. These counts explain coverage only.

| Historical run | Draws including repeats | Distinct SQL questions |
|---|---:|---:|
| Original Qwen off-policy 2M | 6,304 including 81 abstentions | 6,093 |
| GOLD D2 2M | 8,964 including 105 abstentions | 8,612 |
| Qwen common teacher off-policy 250K | 1,293 | 1,283 |
| Qwen on-policy forward 250K | 1,480 | 1,465 |
| Qwen on-policy reverse 250K | 1,615 | 1,599 |
| Pruned on-policy forward KL 250K | 1,408 | 1,024 |
| Pruned on-policy forward KL 2M | 11,008 | 1,024 |

The [original Qwen replay](https://modal.com/apps/ansh251/main/ap-LFJM9T0ybiJZEcXYFu4mqo) reproduced the logged 2,000,016 tokens. The tokenizer emitted a regex warning. The count is reconstructed from sampler order, without an example-level training log.

## Next experiment

[Results after removing the screen cap](WideTakeaways.md) include both eligible and
visited counts. A full pass over all questions would require a different token
budget and an explicit choice for cases where pruning leaves the prompt unchanged.
