# Does shorter reasoning earn a better advantage?

## Question

On the same SQL prompt, does a longer explanation accumulate a worse Qwen–student log ratio? Does shortening track the held-out losses?

## Prediction

If length drives the regression, the shorter explanation should frequently win even with identical SQL. We would also expect larger accuracy drops where reasoning shortened most. This is a retrospective check.

## Controlled settings

Use the [250K run](Screen250kTakeaways.md), [training execution audit](SQLRegressionTakeaways.md) and original benchmark. Run `python length_audit.py DIRECTORY` with the original student tokenizer.json, training.json from reward_audit.py, the two benchmark scored files named before.json and after.json, and rollouts.json containing the 179 saved rollout arrays in update order (pilot through 25, continuation from 26). Exclude non-SQL training examples. Compare all pairs within each four-draw group, excluding ties in length or advantage. Measure stripped thinking and SQL separately with the student tokenizer. Total length uses the original sampled token count.

## Measured results

| Budget | Correct before → after | Paired parsed cases | Median thinking before → after | Shorter whole response wins | Shorter thinking wins with identical SQL |
|---|---:|---:|---:|---:|---:|
| Zero, separate | 324 → 333 | 576 | 0 → 0 | 105/206 | — |
| Low | 967 → 885 | 1,340 | 40 → 34 | 284/480 | 43/84 |
| Medium | 566 → 521 | 970 | 68 → 45 | 283/493 | 36/64 |
| High | 336 → 323 | 732 | 89 → 69 | 416/694 | 27/46 |

All cases count for accuracy. Length medians require parseable reasoning at both checkpoints. Across 194 identical-SQL comparisons, shorter thinking ranked higher 106 times. Averaging raw reward margins within prompts favored shorter thinking on 57/99 prompts. Opposite advantage signs occurred in 101 pairs, 53 favoring shorter and 48 favoring longer. High alone split 18 to 9, low 16 to 21, medium 19 to 18.

Short minus long mean log probability was +4.19 for Qwen and +2.44 for the student, leaving +1.75 in raw reward. On high the corresponding differences were +8.64, +4.07 and +4.57. These are full-path scores and include the SQL conditioned on the explanation.

## Explanation

Shorter responses had a modest relative advantage. A lower score for a longer response need not make its advantage negative because the sign depends on all four draws. Low had the largest accuracy loss despite the smallest reduction in thinking. On low, thinking shortened in 133/182 parsed losses and 74/99 recoveries. Shortening alone does not distinguish them.

## Limitations

The 194 pairs share draws and cover only 99 prompts. Identical SQL controls the final query, while explanation content still varies. Different budgets have different questions and baseline difficulty. A log-ratio difference does not isolate tokenizer effects or establish a causal length penalty.

## Next experiment

Score paired concise and expanded versions of the same reasoning on fixed prompts, preserving the facts, SQL and response format. Measure teacher and student log-probability changes separately for reasoning and SQL before changing the training objective.
