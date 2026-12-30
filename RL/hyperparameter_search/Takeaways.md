# Which GRPO settings improved SQL accuracy?

**Keep a peak learning rate of 1e-5 and β = 0.01 for the next run.** After one pass the model answered 433 of 1,000 validation cases correctly, up from 398. It followed the requested thinking budget in 920 cases, up from 896. Increasing the rate further produced shorter answers and better budget adherence, but fewer correct SQL results.

## Why start with the learning rate?

In [1F](../infrastructure_selection/part_b_rl_profiling/exp_1f_colocated_rl/Takeaways.md), the peak learning rate was 1e-6 and β was 0.01. Gradient norms ranged from 0.135 to 0.202, below the clipping threshold of 1.0. The model moved gradually away from SFT-1. Rescoring the same answers before and after updates 5 and 10 gave estimated changes of 0.000067 and 0.000056 nats per token.

![Prior 1F run. Estimated divergence from SFT-1 increased from zero to 0.000302 nats per token over ten updates.](prior_1f_reference_kl.svg)

**Prediction.** A higher learning rate may help within one short pass. The chart measures policy movement on changing training batches. It cannot tell us whether a faster change would produce better SQL.

## 1 · Learning rate at fixed β

Each candidate starts from SFT-1 and sees the same 1,481 questions once. We scored the same 250 validation questions under four thinking budgets. The SFT-1 row records the starting model before any updates.

| Run | Peak rate | β | Accuracy at 12 | Final accuracy | Gain vs SFT-1 (pp) | Budget adherence | Final reference KL | A10 seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT-1 | — | — | — | 39.8% | — | 89.6% | — | 221 |
| LR1 | 1e-6 | 0.01 | 40.6% | 41.0% | +1.2 | 90.7% | 0.00084 | 1214 |
| LR2 | 3e-6 | 0.01 | 41.7% | 41.3% | +1.5 | 92.5% | 0.00370 | 1159 |
| LR3 | 1e-5 | 0.01 | 41.8% | 43.3% | +3.5 | 92.0% | 0.01043 | 1111 |
| LR4 | 3e-5 | 0.01 | 40.2% | 42.7% | +2.9 | 93.2% | 0.04234 | 1084 |
| LR5 | 1e-4 | 0.01 | 40.7% | 40.6% | +0.8 | 98.2% | 0.28675 | 932 |

**Why try higher rates?** At halfway, 3e-6 and 1e-5 differed by one correct answer. By the end, 1e-5 fixed 42 cases that 3e-6 missed and lost 22 that 3e-6 got right. That net gain of 20 came with five fewer budget-adherent answers. Against SFT-1, 1e-5 fixed 67 cases and lost 32. No gradient reached the clipping threshold of 1.0 across all seven trials. At most 0.056% of sampled token ratios fell outside 0.8–1.2 in any update.

Accuracy at 1e-5 rose from 41.8% to 43.3% over the second half. Since our highest rate was still improving, we tried 3e-5 and 1e-4 with the same KL penalty, prompt order and validation set. We expected a larger step might help the model learn more in one pass.

### What changed when we increased the rate again?

**At 1e-4, the model became much better at staying within budget. It barely improved at answering SQL questions.** It got 407 validation cases right halfway through training and 406 at the end. Of the 982 final answers that met the budget rules, 578 still returned the wrong result or otherwise failed verification. An answer can finish on time, use the expected thinking structure and still contain a bad query.

Compared with 1e-5, the 1e-4 run had 62 more budget-compliant answers but 27 fewer correct answers. Its final sampled KL was about 27 times as large. KL measures how much the model changed its token probabilities. It cannot tell us whether those changes helped. The tradeoff at 3e-5 was smaller, with 12 more compliant answers and six fewer correct answers. Since SQL accuracy was the primary measure, we kept 1e-5. A different seed could reverse the six-answer gap.

### What did the trainer see?

Each cell compares the average of updates **1–5 → 19–23**. We left out update 24 because it had only nine questions. Each full update sampled eight answers for each of 64 questions. The runs saw the same questions at each step, but the early and late windows contain different questions. Use the fixed validation results above to judge learning.

| Peak rate | Tokens per answer | Correct training answers | Within budget | Questions with mixed results |
|---|---:|---:|---:|---:|
| 1e-5 | 106 → 95 | 33.6% → 36.5% | 88.8% → 93.4% | 54.4% → 54.2% |
| 3e-5 | 104 → 93 | 34.9% → 39.3% | 89.8% → 93.1% | 53.8% → 51.9% |
| 1e-4 | 101 → 72 | 36.1% → 37.0% | 91.1% → 98.0% | 54.4% → 50.5% |

At the two lower rates, answers shortened by about 11%. At 1e-4 they shortened by about 28%. The verifier gave no bonus for brevity or budget adherence. It rewarded correct SQL and counted an incomplete query cut off at the limit as wrong.

**Why does length normalization allow this?** GRPO compares the eight answers to each question. If all eight succeed, mean reward is one but each answer has zero relative advantage. If all eight fail, mean reward is zero and the same thing happens. Only mixed groups tell the policy which answers to favor. At 1e-4 about half the late groups still supplied this signal.

The [trainer](../infrastructure_selection/part_b_rl_profiling/exp_1e2_grpo_correctness/trainer.py) averages the token losses within each answer. For equal advantage magnitudes, a token in a 50-token answer gets four times the weight of a token in a 200-token answer. That applies to reinforcing correct answers as well as discouraging incorrect ones. The weighting alone cannot predict whether answers will get shorter.

The [per-update measurements](training_trends.csv) record rates as fractions and lengths in generated tokens. They combine reasoning, tags and SQL. We cannot tell which part shortened or whether shorter answers earned higher rewards within the same question. The [investigation dashboard](README.md#investigate-reward-and-answer-length) shows these trends and the overlap between correctness and adherence.

## 2 · KL penalty at the selected rate

**Prediction.** Removing the penalty may give the model more freedom to improve. A stronger penalty may preserve budget adherence while limiting improvement. We reused the selected stage 1 run for KL2.

| Run | Peak rate | β | Accuracy at 12 | Final accuracy | Gain vs SFT-1 (pp) | Budget adherence | Final reference KL | A10 seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| KL1 | 1e-5 | 0 | 40.8% | 42.7% | +2.9 | 91.4% | 0.01349 | 1120 |
| KL2 | 1e-5 | 0.01 | 41.8% | 43.3% | +3.5 | 92.0% | 0.01043 | reused |
| KL3 | 1e-5 | 0.05 | 42.5% | 43.1% | +3.3 | 90.8% | 0.00700 | 1122 |

**Why keep β = 0.01?** The stronger penalty reduced drift and led at halfway. At the end it fixed 23 cases that β = 0.01 missed but lost 25, and followed the budget 12 fewer times. Removing the penalty produced the most drift and six fewer correct answers than β = 0.01. Neither result makes a strong case for changing the default.

## Where did the improvement come from?

| Thinking budget | SFT-1 accuracy | Selected accuracy | SFT-1 adherence | Selected adherence |
|---|---:|---:|---:|---:|
| Zero | 40.0% | 42.8% | 98.8% | 99.6% |
| Low | 42.0% | 45.6% | 77.6% | 87.2% |
| Medium | 38.0% | 42.8% | 83.2% | 81.2% |
| High | 39.2% | 42.0% | 98.8% | 100% |

Accuracy rose at every budget. Low-budget adherence accounted for 24 extra compliant answers. Medium-budget adherence **fell by five answers**, so the overall gain hides a regression. Both sources improved, from 54.3% to 57.3% on Gretel and 10.5% to 15.1% on Shop SQL. Shop SQL remains the harder set.

## Evidence and limitations

[Learning-rate jobs](https://modal.com/apps/rl-exp/main/ap-iOzHKUHikuDim25fH9CPUT) · [Higher-rate jobs](https://modal.com/apps/rl-exp/main/ap-Ybmh1covTNM65n3xHs7Pqu) · [KL jobs](https://modal.com/apps/rl-exp/main/ap-6v5q4453TBXCW2BT7FL45I) · [Validation results by checkpoint, source and budget](validation.csv) · [Rebuild the interactive plots](README.md#reproduce-the-comparison)

Seed 42 fixed the order and budget assignments. Every candidate generated 11,848 answers across 23 full updates and one nine-question update. The verifier left a judgment unresolved in 1, 2, 2, 2, 1, 1 and 1 training groups for LR1 through LR5, KL1 and KL3 respectively. We excluded those whole groups from gradients. All 1,000 validation cases were scored at every checkpoint. CSV wins and losses compare with SFT-1. Each question appears under four budgets, so the cases are correlated.

Reference KL is sampled in nats per token before update 24, which has just nine questions. A10 seconds measure worker time including validation. SFT-1 includes the disposable smoke update. Total time across workers was about 2.21 A10-hours, excluding the shared CPU verifier. These timings are not an invoice.

**What remains open?** One seed and one pass cannot establish whether the small leads persist over a four-pass cycle. In the planned Dr. GRPO comparison, record reasoning length, SQL length and reward for each answer. Compare correct and incorrect answers within the same mixed group. To isolate the effect of length weighting, change only the loss denominator while keeping advantage normalization and the rest of training fixed.
