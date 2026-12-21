# Why did zero improve while thinking declined?

## Question

Does the difference persist on exactly the same questions? Is it driven by fewer execution failures or by better results from runnable SQL?

## Prediction

A general improvement in direct SQL selection should produce more gains than losses among queries that ran at both checkpoints. This retrospective check follows the [length audit](LengthTakeaways.md).

## Controlled settings

Use the [original-panel evaluation and checkpoint paths](Screen250kTakeaways.md#original-sft-benchmark-follow-up).
Run `python paired_budget_audit.py DIRECTORY budgets.csv` with before.json and after.json from the two scored.json files, the evaluated prompts.json and the original tokenizer.json. The [audit](paired_budget_audit.py) pairs 576 source IDs. Each has the same schema, question, reference and fixture with only the budget instruction changed. Each source has one assigned reasoning budget. The remaining 2,485 main questions have no paired zero run here.

## Measured results

| Assigned budget | Sources | Zero SFT → KL | Thinking SFT → KL |
|---|---:|---:|---:|
| Low | 192 | 132 → 135 | 129 → 120 |
| Medium | 192 | 112 → 107 | 112 → 102 |
| High | 192 | 80 → 91 | 83 → 80 |
| All | 576 | 324 → 333 | 324 → 302 |

At baseline, each mode uniquely solved 52 cases. After training zero uniquely solved 82 and thinking uniquely solved 51. Both solved 251. The net 31-case gap is 5.38 percentage points.

| Correctness changes | Zero | Thinking |
|---|---:|---:|
| Failed or rejected → correct | 29 | 23 |
| Correct → failed or rejected | 6 | 21 |
| Runnable wrong → correct | 36 | 41 |
| Correct → runnable wrong | 50 | 65 |
| Net | +9 | −22 |

Unknown-column errors (MySQL 1054) fell from 76 to 47 at zero and from 63 to 57 with thinking. These counts include changes that did not improve accuracy. Truncations fell from 4 to 1 and 9 to 0 respectively.

## Explanation

Zero gained 23 net correct cases across the execution boundary and lost 14 among runnable pairs. Thinking gained 2 and lost 24 respectively. The difference between those changes is 21 plus 10. This contradicts the prediction that zero improved on runnable pairs.

On 40 sources both modes were initially correct and only thinking became wrong. Thirty still ran and ten failed. In the opposite direction 14 lost only zero. On seven of the 40, the new thinking SQL omitted a year literal present in the reference and new zero SQL. Six mentioned a missing year inside the reasoning block. For example, source 37038 asked for 2019 production in Russia. Zero retained both conditions. The reasoning mentioned 2019 but the query retained only Russia.

## Limitations

A year mention does not establish understanding. The budget instruction and generated prefix both change. This cannot isolate a causal effect of the trace. The zero result is panel-specific. On the other frozen panel zero fell from 337 to 330. Different assigned budgets also cover different sources.

## Next experiment

For the 40 isolated losses and the 14 reverse cases, hold the trained checkpoint and thinking prompt fixed. Compare greedy SQL after the original SFT explanation versus the trained explanation, stopping the supplied prefix before SQL. Test whether swapping the explanation restores omitted constraints.
