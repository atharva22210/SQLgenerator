# Paired thinking instructions on SQL validation questions

## Question

Does the accuracy gradient reflect different questions, the instruction, or both?

## Prediction

If question selection contributes, the original high group should remain harder with a common instruction. If longer instructions hurt on average, within-question losses should exceed gains.

## Controlled settings

Sample 96 validation questions per teacher-length group using seed 42. For every question, replace only the budget prefix and keep all schema and question tokens. Greedy cached decoding, 1,536 output tokens, the same 8M checkpoint and populated MySQL execution judge for all 864 responses.

## Measured results

Correct answers out of 96 by original group and requested instruction:

| Original group | Low | Medium | High |
|---|---:|---:|---:|
| Low | 69 | 62 | 61 |
| Medium | 58 | 57 | 52 |
| High | 42 | 37 | 39 |

Low to high gained 23 and lost 40. Low to medium gained 18 and lost 31. Medium to high gained 24 and lost 28. Median generated reasoning lengths were 45.5, 68.5 and 90 tokens. Runnable totals were 231, 229 and 227 out of 288. Output-limit hits were 3, 4 and 1. [Generation](https://modal.com/apps/ansh251/main/ap-ZnrCgJftv4ObYCpgculm3G) · [Scoring](https://modal.com/apps/ansh251/main/ap-hKsesl86aD93OcnmTVRuUo)

## Explanation

The original groups retain their accuracy ranking under every common instruction. Full-split median gold SQL lengths rise from 20 to 28 to 35 tokens, and joins occur in 36/1343, 135/973 and 147/745 queries. Longer requested traces also reduced mean accuracy on this balanced sample. Truncation was rare.

A follow-up audit found one budget per training question–schema pair across
39,659 distinct pairs. The share of original gold queries containing
`JOIN` was 3.3%, 16.6% and 32.3% across the budgets. The corresponding Qwen
training targets contained joins in 3.0%, 17.8% and 36.2% of examples. The
budget instruction therefore correlates with the operation mix during
training. In the paired evaluation, only three of the 40 low-to-high
regressions added a join. Twenty-five ran and returned different results.
For example, high added a filter on employee name to a question that asked
for average salary across all employees. The example illustrates one way a
longer response can change otherwise correct SQL.

## Limitations

One checkpoint, a single question sample and one fixture per question. Difficulty is measured relative to this model. Equal weighting of original groups differs from their natural proportions. These comparisons cannot establish which trace statements caused a wrong SQL choice.

## Next experiment

Compare generated SQL and traces for the 40 regressions and 23 improvements, focusing on changed joins, filters, and aggregations.
