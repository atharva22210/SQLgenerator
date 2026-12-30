# GRPO with up to 16 rollouts per question

## Question

Can topping up questions with constant rewards give GRPO more useful comparisons, and does the policy improve across a full cycle of all four thinking budgets?

## Prediction

Extra samples should turn some all-correct and all-incorrect groups into mixed groups. Those groups contribute a relative-reward gradient once they contain both outcomes. The extra waves should increase generation time. Peak memory should depend more on the 64 active vLLM sequences, 16-answer learner microbatch, and longest responses in the update than on the total number of answers collected across waves.

## Controlled settings

- Start from the original SFT-1 checkpoint. Use the selected [learning rate and KL penalty](../hyperparameter_search/Takeaways.md) of 1e-5 and 0.01 with the same two-update warmup and 0.2 clipping threshold.
- Use the frozen pool of 1,200 Gretel and 281 Shop SQL training questions. Reproduce the sweep's first-pass order and rotate the budget over the next three passes. Each question sees each budget once over 96 planned updates. This run visits the unique pool without a fixed source sampling quota.
- Start every group with eight answers at temperature 1. Add pairs of answers to fully scored constant-reward groups until they are mixed or reach 16. Exclude a whole group from the update if any of its rewards remain unresolved. Normalize the answer losses within each prompt before averaging prompts, so topping up changes the evidence available for a prompt without doubling its loss weight.
- Use one Modal A10, with up to 64 active sequences, 4,096 scheduled tokens per vLLM iteration, and 16 answers per learner microbatch. The thinking caps are 0, 55, 79 and 512 tokens. The corresponding output caps are 256, 311, 335 and 768 tokens.
- Greedily evaluate the same 250 held-out questions under each budget before training and after each pass. Compare fixed eight-rollout results on 32 of those questions, 16 from each source, before and after the cycle.

## Measured results

SFT-1 reproduced 398 of 1,000 correct greedy answers, 89.6% budget adherence, 97.1% parseability and 0.8% truncation on the held-out set. Greedy accuracy was 54.3% on Gretel and 10.5% on Shop SQL.

The 128 question-budget groups on the fixed eight-rollout slice had one unresolved group. Among the other 127, 59 were mixed, one was all-correct, and 67 were all-incorrect. Pass@1 was 19.3%, pass@4 was 38.3%, and pass@8 was 47.2%. This slice gives both sources equal weight, and its pass rates measure temperature-1 sampling.

| Update | Greedy accuracy | Budget adherence | Parseability | New correct | New incorrect |
|---:|---:|---:|---:|---:|---:|
| 0 | 39.8% | 89.6% | 97.1% | — | — |
| 24 | 43.8% | 92.2% | 97.1% | 76 | 36 |
| 48 | 44.5% | 91.7% | 97.5% | 89 | 42 |
| 72 | 45.6% | 92.4% | 98.3% | 103 | 45 |
| 96 | 45.5% | 92.2% | 97.8% | 99 | 42 |

At update 24, Gretel improved from 54.3% to 57.5% and Shop SQL from 10.5% to 16.3%. Medium-budget adherence fell from 83.2% to 79.6%, even as medium-budget SQL accuracy rose from 38.0% to 43.6%. The fixed-eight experiment reached 43.3% at this checkpoint. The adaptive policy fixed 25 cases that the fixed-eight run missed and lost 20 that it got right.

During pass one, the mixed-group rate rose from 55.0% after the first eight answers to 65.9% after top-ups. The 4,784 extra samples increased the rollout count by 40.4% and consumed 471 seconds of generation time. Top-ups rescued 78 of 529 all-incorrect groups and 84 of 137 all-correct groups. For Shop SQL, they rescued 17 of 202 all-incorrect groups. Peak PyTorch allocation was 7.67 GiB, and device usage at update boundaries reached 8.97 GiB. No OOM occurred in this pass.

At update 48, Gretel reached 58.7% and Shop SQL fell to 16.0%. Low-budget accuracy fell to 42.4% after reaching 45.2% at update 24. Pass-two top-ups moved the mixed-group rate from 54.9% to 65.2% and used 4,792 extra samples.

At update 72, Gretel reached 59.7% and Shop SQL reached 17.2%. Truncation fell to 0.1%. The third pass had 52.3% mixed groups before top-ups and 63.3% afterward. PyTorch allocation reached 8.47 GiB in update 49, which generated a 768-token answer. Update 20 had more rollouts and peaked at 4.61 GiB.

The last pass fixed 20 cases that were wrong at update 72 and lost 21 that were right. That left the final checkpoint at 455 correct greedy answers, one fewer than at update 72. The final model found a correct answer within eight temperature-1 attempts on 129 of its 545 greedy misses.

Modal preempted the CPU verifier during updates 51 and 68. The first replacement for update 51 timed out on one reference query, and the next replacement rebuilt complete coverage. The GPU worker continued both times. The evaluation-only recovery reused all 1,731 audited typed caches after fixture registration. The training worker had rebuilt its references on each verifier start.

All 96 optimizer updates completed and the final policy was checkpointed. Peak PyTorch allocation was 8.47 GiB and the highest device use observed at an update boundary was 9.69 GiB. The final greedy panel completed. The original sampled evaluation omitted the verifier handle, and its first recovery reached the two-hour training limit. A later inference-only run loaded `latest.pt`, verified the frozen validation manifest, and scored all 1,000 question-budget pairs with eight temperature-1 rollouts each. It saved `probe-096-full.json` and the original paired slice as `probe-096.json`.

| Sampled validation | Groups | Pass@1 | Pass@4 | Pass@8 | Mixed groups |
|---|---:|---:|---:|---:|---:|
| Final checkpoint · full set | 1,000 | 36.1% | 51.8% | 57.3% | 44.2% |
| Original SFT-1 · matched slice | 127 | 19.3% | 38.3% | 47.2% | 46.5% |
| Final checkpoint · matched slice | 127 | 31.0% | 50.0% | 57.5% | 48.0% |

The matched comparison excludes one group with an unresolved SFT-1 reward. All 1,000 groups in the final full set had complete rewards. Pass@4 estimates the chance of at least one correct output in four draws from each eight-answer group. Pass@8 is the share of groups with at least one correct output among all eight.

| Final sampled slice | Groups | Pass@4 | Pass@8 |
|---|---:|---:|---:|
| Gretel | 668 | 66.3% | 72.0% |
| Shop SQL | 332 | 22.6% | 27.7% |
| Zero | 250 | 51.5% | 56.4% |
| Low | 250 | 52.4% | 57.6% |
| Medium | 250 | 52.5% | 58.8% |
| High | 250 | 50.6% | 56.4% |

The full sampled panel had 131 all-correct, 442 mixed, and 427 all-incorrect groups. The median response was 101 tokens and the 95th percentile was 156 tokens. The reasoning median and P95 were 55 and 91 tokens among the 7,933 parsed reasoning spans. SQL median and P95 were 26 and 65 tokens across all sampled answers. Six of 8,000 responses were truncated. Sampled SQL parseability was 91.2%.

| Greedy slice | SFT-1 accuracy | Update 96 accuracy | SFT-1 adherence | Update 96 adherence |
|---|---:|---:|---:|---:|
| Gretel | 54.3% | 59.6% | 91.9% | 91.6% |
| Shop SQL | 10.5% | 17.2% | 84.9% | 93.4% |
| Zero | 40.0% | 44.8% | 98.8% | 99.2% |
| Low | 42.0% | 44.8% | 77.6% | 86.8% |
| Medium | 38.0% | 47.6% | 83.2% | 82.8% |
| High | 39.2% | 44.8% | 98.8% | 100.0% |

Over the cycle, 19,802 top-up answers raised the rollout count from 47,392 to 67,194, an increase of 41.8%. They raised the mixed-group rate from 53.1% to 64.4%, adding useful relative rewards to 669 of 2,774 initially constant groups. The final pair of attempts, from 14 to 16, added 111 mixed groups for 4,426 answers, or 1.9 percentage points across the whole training panel. Ten groups had unresolved rewards and were excluded from optimization. Top-up generation totaled 28.3 minutes. The median full training update took 51.1 seconds.

## Explanation

Top-ups found an opposite reward in 419 of 819 initially all-correct groups and 250 of 1,955 initially all-incorrect groups. On Shop SQL, 45 of 743 initially all-incorrect groups recovered. At the final greedy checkpoint, 132 of 275 Shop errors were execution-result mismatches and another 63 were unknown-column errors. The main accuracy gap remained even with 96.4% SQL parseability.

Among 3,814 mixed groups, correct answers averaged 3.5 fewer response tokens than incorrect answers within the same question and budget. The SQL portion was shorter by 2.3 tokens on average. Across complete batches, average response length fell from 100.7 tokens in the first pass to 92.2 in the fourth, while mean per-token entropy fell from 0.421 to 0.297 nats. These are associations on the sampled outputs. On the fixed validation questions, medium-budget accuracy gained 9.6 points while medium-budget adherence finished 0.4 points below SFT-1.

## Limitations

This is one seed. All four budgets share questions, so the 1,000 greedy cases are correlated. The four-pass run changes both the rollout schedule and the amount of training relative to the one-pass sweep. The first eight versus all sampled answers measure the effect of top-ups on group composition, while a separate matched run would be needed to isolate their effect on final model quality. The held-out panel measures SQL generation on answerable questions.

## Next experiment

A matched fixed-eight training run could isolate how much the added mixed-group signal changes final accuracy. Keep the data order, budget rotation and optimizer settings the same for that comparison.

[Modal training run and logs](https://modal.com/apps/rl-exp/main/ap-Ng11BPgv2SGccRm3rv2SBu) · [Completed sampled validation](https://modal.com/apps/rl-exp/main/ap-i160p0klsg3MNrO7G0FAtl)

The committed run artifacts are in `sqlgen-sft-data:/rl_experiments/grpo-full-cycle/20261230-115445-dynamic16/`. Download `history.jsonl`, `valid-*.json` and `probe-*.json` into one local directory. The local report also reads `rollouts/*.json` when present. With the dashboard dependencies installed, run `python -m RL.full_cycle.report <directory>` from the repository root. The report writes `metrics.json`, `dashboard/dashboard.html`, `validation.html` and TensorBoard event files. Run `python -m RL.full_cycle.investigate <directory>` to build the consolidated `investigation.html` dashboard. Keep raw rollout evidence on authorized storage.
