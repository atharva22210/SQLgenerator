# Grouped KL at 250K rollout-associated tokens

## Question
Does the student retain reasoning termination after warmup and improve SQL execution over original SFT?

## Prediction
The frozen reference may limit drift as the learning rate reaches its peak. Only the KL variant passed warmup, so the effect of the anchor alone remains unmeasured.

## Controlled settings
Continue the [KL pilot](README.md) at update 25 (39,907 tokens). Keep seed 42, β 0.02,
two prompts with four responses each, cap 1,536, peak LR 2e-5, 60K warmup and 2M horizon.
One L40S runs through the first complete update reaching 250K cumulative tokens.
The control stays at 40,008 tokens. Stop for nonfinite metrics or three consecutive
updates with all eight responses truncated.

## Measured results
[Modal submission](https://modal.com/apps/ansh251/main/ap-ASVb4i6aQ2it7lLsvlhhco)
on December 20, 2026, call `fc-01MA9RX74CVV5JWETAACRMSXK0`. Training finished at update 179 with 250,978 tokens.
The [pilot](https://modal.com/apps/ansh251/main/ap-GYjwJ1QlyeMj5cdw6DGHbX) completed
200/200 training responses with clipping on 25/25 updates.
On sqlgen-sft-data, the continuation writes history and snapshots under
`sft/runs/grouped-termination-recovery-kl002-20261220-v1-screen250k/`.
Snapshot names indicate thresholds. Read actual token counts from checkpoint metadata.

### Frozen-panel evaluation

[Modal evaluation](https://modal.com/apps/ansh251/main/ap-WiW7U2acHRMCPeWElI7KuG)
used the immutable tokens-250000.pt snapshot. Under sqlgen-sft-data/sft/evaluations,
compare grouped-termination-recovery-kl002-20261220-v1-screen250k-tokens-250978
with qwen-filtered-high-token-share-8m-20261215-v1-d2-frozen-panel-baseline.
Each scored.json has matching greedy IDs. The -pass4 directories have four
samples per SQL case at temperature 0.8, top-p 0.95, seed 42 and cap 1,536.

Counts below run from original SFT to grouped KL. Each budget has 576 SQL cases.

| Budget | Greedy correct | Pass@4 | Lost | Gained | Truncated | Median reasoning tokens |
|---|---:|---:|---:|---:|---:|---:|
| Zero | 337 → 330 | 382 → 392 | 62 | 55 | 4 → 1 | 0 → 0 |
| Low | 338 → 296 | 409 → 368 | 93 | 51 | 2 → 0 | 45 → 37 |
| High | 324 → 308 | 398 → 387 | 81 | 65 | 10 → 1 | 85 → 65 |
| Total | 999 → 934 | 1,189 → 1,147 | 236 | 171 | 16 → 2 | — |

The explicit abstention proxy fell from 266/300 to 0/300 at zero and
298/300 to 0/300 at low. All 600 KL final answers contained a SQL tag,
SELECT or WITH. Sample inspection confirmed queries on missing-context cases.

## Explanation
Termination held as predicted, but greedy accuracy fell 3.76 percentage points.
Low-budget length adherence improved from 461 to 565 cases while execution lost
42 net successes. Shorter responses may reflect a preference for producing SQL
quickly even when context is missing. These observations do not identify the cause.

## Limitations
One seed and no matched 250K control prevent attributing changes specifically to KL.
Fixture agreement and lexical abstention are proxies. The panel reuses questions
across budgets and has no medium or independent out-of-distribution test.

## Next experiment
Keep original SFT as the baseline. Compare earlier saved milestones on the same
abstention prompts to locate when SQL attempts displaced requests for context.
Inspect rewards for those two response types before extending training.

## Original SFT benchmark follow-up

Would the regression persist on the original 3,061 SQL cases? The smaller panel
suggested a decline. The [full evaluation](https://modal.com/apps/ansh251/main/ap-8H1GdHWXvXzG6frmtqzMm4)
used the same 250,978-token milestone, archived prompts, greedy inference and
MySQL judge as the [original comparison](../../03_off_policy_self_distillation/Takeaways.md).
On sqlgen-sft-data under sft/evaluations, the baseline is
`50m-self-distill-original-sft-baseline-v1` and the new evaluation is
`grouped-termination-recovery-kl002-20261220-v1-screen250k-original-3061-250978`.

| Budget | Cases | SFT correct | KL correct | Lost | Gained | Change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Low | 1,343 | 967 | 885 | 183 | 101 | −6.11 |
| Medium | 973 | 566 | 521 | 141 | 96 | −4.62 |
| High | 745 | 336 | 323 | 110 | 97 | −1.74 |
| Main | 3,061 | 1,869 | 1,729 | 434 | 294 | −4.57 |
| Zero, separate | 576 | 324 | 333 | 56 | 65 | +1.56 |

Greedy execution fell from 61.06% to 56.48%. Low accounted for 82 of 140 net
losses. Changes use unrounded counts. The separate zero gain does not enter
the main score. The comparison measures the whole recipe and cannot isolate
the KL term. Compare earlier milestones on the same panel to locate the decline.
