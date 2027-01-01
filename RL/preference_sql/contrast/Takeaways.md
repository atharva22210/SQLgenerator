# Contrast-set RPO with step-8 replay KL

## Question and prediction

Can real near-miss preferences on counterfactual SQL questions make held-out Shop SQL problems solvable while preserving ordinary accuracy? The earlier mined RPO run regressed on both frozen sources, despite higher repair scores on synthetic questions. We expect near misses that isolate a SQL decision and replay KL under every budget to transfer better. A same-data chosen-answer control separates the pairwise term from the training data and retention loss.

## Controlled settings

- Start both arms from the original 192-question distillation checkpoint at step 8. Draw Y− from its actual outputs and verify the authored Y+ on two populated MySQL fixtures. Prefer executable near misses. Require a common compatible natural prefix for positive thinking budgets.
- Build counterfactual families for ranking, date boundaries, predicate changes, joins, distinct counting, grouping, and WHERE versus HAVING. The four budget prompts use the original limits of 0, 55, 79 and 512 reasoning tokens. Hold out whole schema families. Check all candidate questions against the 1,481 frozen RL training questions and 250 frozen validation questions, plus the official Shop SQL holdout. Reuse unused prior candidates for targeted repairs and stable replay while excluding examples previously selected for preference training.
- Aim for an approximately 320-row one-pass run in each arm. Initial targets per source and budget are 16 repairs, eight contrast examples and 16 replay contexts. Fit both arms to the same available data. Require actual verified repair signal and already-correct replay in every source and budget.
- Use AdamW at 1e-5, batch 16, beta 0.1 and chosen SQL weight 0.5. RPO adds the pairwise preference term. Both arms use forward KL with weight 0.5 on the same verified reference trajectories, applying no hard labels on replay. Save update 4 and the final checkpoint.
- Compare on a disjoint contrast-family development panel and the fixed 166-question Gretel/Shop validation panel. Use eight draws at temperature 1, original seeds and separate greedy decoding on the fixed panel. Inspect credited successes among the previously all-wrong Shop SQL prompts. Run up to four A10 inference workers during mining and final scoring, with a shared read-only native MySQL judge.

## Initial data audit

The candidate pool contains 966 questions, including 348 counterfactual questions across 84 families. Reserve 116 of those questions in 28 database-disjoint development families. The frozen RL and official Shop SQL overlap checks were applied before mining. MySQL verified 1,932 reference answers across two fixtures and 2,208 directional differences against neighboring reference queries. No optimization ran during this audit.

## Final selection

The first mining pass yielded 106 eligible examples and missed the high-budget coverage gate. Additional mining drew fresh SQL after shortened model-written thinking prefixes. Both SQL branches share the exact same prefix. We tightened the near-miss audit after reviewing candidates, including rejecting SQL that does not query a relevant base table and reasoning that commits to an incompatible operation or unrelated concepts. Replay includes ordinary questions with at least two verified correct answers in eight initial draws. Of 120 replay contexts, 45 came from questions with at least five correct draws and 75 came from intermittently correct questions.

The final one-pass pool has 218 unique examples, 109 per source style. It contains 56 targeted repairs, 42 contrasts and 120 replay contexts. The budget counts are 78 zero, 44 low, 42 medium and 54 high. Of the 98 preference pairs, 56 used the original natural trace and 42 used a freshly sampled SQL continuation after a shortened natural prefix. All seven decisions are represented in the contrast training pool, with one join contrast. This is smaller and more replay-heavy than the initial 320-row target because the eligible pair supply differed across budgets.

## Measured results

Both arms finished 14 updates. Step 4 and step 14 were saved separately for both arms. Temperature-1 measurements use eight samples per prompt. Two Shop SQL prompt groups had an unavailable baseline verdict, leaving 662 fully paired sampled groups. Greedy accuracy uses all 664 prompts.

| Checkpoint | Greedy | Pass@1 | Pass@4 | Pass@8 | Gretel pass@1 | Shop SQL pass@1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Distillation step 8 | 30.72% | 21.26% | 37.50% | 43.35% | 34.53% | 7.92% |
| Chosen answer + replay KL | 32.83% | 20.26% | 36.59% | 42.75% | 33.66% | 6.78% |
| RPO + replay KL | 29.37% | 18.84% | 35.77% | 42.90% | 31.29% | 6.33% |

| Checkpoint | Contrast pass@1 | Contrast pass@4 | Contrast pass@8 | Entire families with at least one correct answer on every member |
| --- | ---: | ---: | ---: | ---: |
| Distillation step 8 | 5.28% | 11.81% | 15.52% | 0/28 |
| Chosen answer + replay KL | 5.17% | 14.45% | 20.69% | 1/28 |
| RPO + replay KL | 2.37% | 6.76% | 10.34% | 0/28 |

## Explanation and limitations

The pairwise term was the controlled difference between the two arms. With otherwise matched examples, optimizer, and replay loss, RPO lowered real-set pass@1 by an additional 1.42 points relative to the control and lowered parseability from 82.55% to 80.21%. Initializer parseability was 85.08%. The replay KL started at zero in both arms and was 0.0476 nats per scored replay token in the final RPO batch, versus 0.0257 in the control. These are on the final training replay contexts. Both runs lost sampled pass@1 compared with initialization, so adding replay KL at weight 0.5 did not preserve accuracy in this pilot.

On the previously all-wrong Shop SQL prompts, RPO gained six native fixture matches and the control gained four. Manual SQL review supported four RPO groups across three unique questions and two control groups across two questions. Each supported RPO group produced one correct answer in eight draws. One control group produced two. Several apparent gains matched the fixture while omitting a required condition, such as the launch-date interval. This audit covers newly credited groups and does not regrade the aggregate metrics.

## Decision

Neither checkpoint cleared the preset combination of ordinary retention, genuine Shop SQL recovery, and unseen contrast accuracy. Keep the existing step-8 starting point rather than promoting one of these preference checkpoints into GRPO. The remaining unmeasured question is whether a more diverse supply of executable single-decision negatives, especially for joins, can improve the trade-off at lower update pressure. This test used one training seed and one pass.

## Run artifacts

Native receipts, candidates, mining shards, selected contexts, checkpoints, and scoring outputs are stored under `sqlgen-sft-data:/sft/runs/sft1-step8-contrast-rpo-v1/`. The local summary, frozen training selection, and reviewed recovery examples are under `artifacts/rl/contrast-rpo-pilot/`.

[Native audit and primary mining](https://modal.com/apps/rl-exp/main/ap-dRqOTXoU3tU60iymMKu5dG) · [Matched training and evaluation](https://modal.com/apps/rl-exp/main/ap-BOiWqvObVFJn9GY8NP17NS)
