# Asking the same SQL question with different thinking budgets

Longer requested reasoning did not improve accuracy on this paired sample.
The original high group also remained harder under every common instruction.

## Question

Does the low-to-high accuracy gap come from different question groups, the
requested thinking instruction, or both?

## Prediction

If question selection matters, the original high group should remain harder
when every group receives the same instruction. If longer instructions hurt,
within-question regressions should outnumber improvements.

## Controlled settings

| Setting | Value |
| --- | --- |
| Checkpoint | Same reasoning-only Qwen-data 8M checkpoint as the execution report |
| Questions | 96 from each original length group; 288 distinct questions; seed 42 |
| Instructions per question | Low, medium and high; only the budget prefix changes |
| Total generated responses | 864 |
| Generation / scoring | Cached greedy decoding; 1,536-token cap; same populated MySQL fixture per question |
| Requested reasoning ceilings | Low 55, medium 79, high 512 student tokens |

## Measured results

Each cell gives correct answers out of 96. Rows identify the question's original
data group; columns identify the instruction used at evaluation.

| Original question group | Ask for low thinking | Ask for medium thinking | Ask for high thinking |
| --- | ---: | ---: | ---: |
| Low | 69 | 62 | 61 |
| Medium | 58 | 57 | 52 |
| High | 42 | 37 | 39 |
| All groups, out of 288 | 169 (58.68%) | 156 (54.17%) | 152 (52.78%) |

| Instruction change | Wrong → correct | Correct → wrong | Net correct answers |
| --- | ---: | ---: | ---: |
| Low → medium | 18 | 31 | −13 |
| Low → high | 23 | 40 | −17 |
| Medium → high | 24 | 28 | −4 |

Median reasoning lengths were 45.5/68.5/90 tokens for low/medium/high. Runnable
answers were 231/229/227 out of 288; output-limit hits were 3/4/1.

## Explanation

The original high group remains harder under all three instructions. The
full validation split has median reference SQL lengths of 20/28/35 tokens and
JOIN counts of 36/1,343, 135/973 and 147/745 across low/medium/high.
Changing only the instruction also changed correctness: low → high lost 17
answers net. Truncation was rare, so it does not explain most regressions.

A training audit found one reasoning budget per question–schema pair across
39,659 pairs. JOIN shares in original SQL were 3.3%/16.6%/32.3%; in Qwen targets,
3.0%/17.8%/36.2%. Budget and operation mix were correlated during training.
Only three of the 40 low → high regressions added a join; 25 ran but returned
different results. One high answer added an employee-name filter to a question
asking for all employees. Extra filters, not just joins, can change the answer.

## Limitations

One checkpoint, one sample and one fixture per question. Equal group weighting
differs from the natural validation mix. These results do not identify which
reasoning sentence caused an error or show that longer thinking is always worse.

## Next experiment

Inspect the 40 regressions and 23 improvements for changed filters, joins and
aggregations. Keep this paired experiment separate from comparing different
low/high question sets.

## Sources

[Checkpoint execution report](../execution/takeaways.md),
[generation](https://modal.com/apps/ansh251/main/ap-ZnrCgJftv4ObYCpgculm3G),
[scoring](https://modal.com/apps/ansh251/main/ap-hKsesl86aD93OcnmTVRuUo).
