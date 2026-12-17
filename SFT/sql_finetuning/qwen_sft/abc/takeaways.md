# Comparing SQL, abstention and chat mixtures

Mixtures A and B had similar SQL accuracy in this single-seed comparison.
Mixture C scored lower on SQL and spent almost half its input tokens on chat.
The experiment did not measure whether chat or abstention quality improved.

## Question

At a fixed 8M input-token budget, how does adding abstention or chat affect SQL
execution accuracy?

## Prediction

We expected chat examples to reduce SQL token exposure. No numerical accuracy
prediction was recorded.

## Controlled settings

| Mixture | SQL draw probability | Abstention | Chat |
| --- | ---: | ---: | ---: |
| A: SQL only | 100% | 0% | 0% |
| B: SQL and abstention | 95% | 5% | 0% |
| C: SQL, abstention and chat | 80.75% | 4.25% | 15% |

These are **example probabilities**, not token shares. All runs start fresh from
the same pretrained model and use the same Qwen release, seed 42, 8M input tokens,
32,768-token update target and 25% direct-answer share within SQL draws. C uses
5,000 frozen chat examples. Muon peaks at 0.00424264 with zero hidden decay;
companion AdamW peaks at 0.000424264 with 0.01 eligible decay. The schedule has
3% warmup followed by cosine decay.

Evaluation uses the same historical batched-Transformers greedy settings,
1,536-token cap, question IDs and populated MySQL fixtures for all models.

## Measured results

| Mixture | Original SQL prompts, N=3,061 | Zero prompts, N=576 | Original instructions on those same 576 questions |
| --- | ---: | ---: | ---: |
| A | 1,878 (61.35%) | 333 (57.81%) | 332 (57.64%) |
| B | 1,889 (61.71%) | 343 (59.55%) | 335 (58.16%) |
| C | 1,603 (52.37%) | 297 (51.56%) | 279 (48.44%) |

| Mixture | SQL examples / input tokens | Abstention examples / input tokens | Chat examples / input tokens |
| --- | ---: | ---: | ---: |
| A | 43,529 / 8,000,050 | 0 / 0 | 0 / 0 |
| B | 41,575 / 7,645,104 | 2,138 / 355,017 | 0 / 0 |
| C | 21,563 / 3,963,861 | 1,149 / 189,250 | 4,047 / 3,847,941 |

A completed 8,000,050 input tokens; B 8,000,121; C 8,001,052. Direct answers are
included in SQL totals. Switching the paired questions to zero fixed/broke
65/64 answers for A, 70/62 for B, and 78/60 for C.

## Explanation

B beat A by 11 original-panel answers (0.36 percentage points). B beat C by
286 (9.34 points). C's chat share was 15.12% of examples but 48.09% of input
tokens. It received only about 52% as many SQL input tokens as B. Reduced SQL
exposure is a plausible explanation for its lower SQL accuracy; this design
cannot separate that effect from interference caused by chat training.

## Limitations

One seed per mixture. A and B's small difference does not establish that
abstention improves SQL. We did not evaluate the intended chat benefit of C or
abstention benefit of B. Historical judge results are preserved here; the later
filtering reports use a separately matched evaluation. Fixture agreement is an
imperfect correctness test.

## Next experiment

Keep B as a practical reference. Evaluate chat and abstention directly before
judging their overall value. To isolate chat interference, match SQL exposure
rather than only total input tokens. The subsequent [forgetting experiment](../../../sequential_behavioral_forgetting/takeaways.md)
asks a different question about a sequential change of tasks.

## Sources

[Shared trainer](../train.py), [launcher](../run.py),
[A and C runs](https://modal.com/apps/ansh251/main/ap-rz6Wntzpx8n6pSDCCry0FY),
[B evaluation](https://modal.com/apps/ansh251/main/ap-1XK2Vu9lRpuxINUXQGjals).
