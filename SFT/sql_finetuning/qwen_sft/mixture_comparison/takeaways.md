# A/B/C data mixture comparison

**Mixture B led the SQL evaluation at 61.71%.** A was close at 61.35%.
C reached 52.37%, a 9.34-point drop from B. B also led on the 576
zero-thinking prompts at 59.55%.

## Question and prediction

At a fixed token budget, how does SQL execution accuracy change when we add
schema-grounded abstention or allocate part of the training mix to chat?
We expected chat to reduce SQL exposure at the same input-token budget.
No numerical accuracy prediction was recorded.

## Controlled settings

| Run | SQL examples | Abstention examples | Chat examples | Zero-thinking share within SQL |
|---|---:|---:|---:|---:|
| B, trace-only pilot | 95% | 5% | 0% | 0% |
| **B, reference** | **95%** | **5%** | **0%** | **25%** |
| A | 100% | 0% | 0% | 25% |
| C | 80.75% | 4.25% | 15% | 25% |

The percentages are sampling probabilities by example. C drew from a
seeded pool of 5,000 chat conversations. Each run used the same pretrained
initializer, seed 42, one A10, and the selected 32,768-token Muon recipe
for 8M non-padding input tokens. The trace-only pilot used the earlier
Qwen release. A, B, and C used the release with fresh direct-answer SQL.
[Training recipe](../hyperparameter_search/takeaways.md) ·
[Dataset and evaluation panel](../data_preparation/takeaways.md)

All checkpoints were evaluated on the same 3,061 original prompts. A, B, and C
also ran on 576 zero-thinking variants of those questions, 192 per original
budget. Cached Transformers generated greedily with a 1,536-token limit.
MySQL 8.4 scored the SQL against the source gold query on one populated
fixture, preserving duplicate rows and respecting top-level gold ordering.
vLLM failed during the parity check and cached Transformers completed the
evaluation.

## Pretrained baseline

The matched baseline uses the exact initializer at
`/vol/pretrained/final-1fa2fb849cc2/raw_init.pt`, before any SFT updates.
It uses the same 3,637 prompt token sequences, greedy decoding limit, and
MySQL fixtures as A/B/C. vLLM failed during the parity check, and the
baseline ran with the same cached Transformers 4.55.4 decoder as A/B/C.

All 3,637 responses reached the 1,536-token output limit. The shared grader
extracted no SQL from 3,632 responses. It rejected four extracted candidates
during SQL parsing and one because it failed the single-query check. No
candidate reached MySQL execution. The result measures end-to-end behavior
under the same SFT prompt and grading format, including the ability to
produce an extractable query.
[Pretrained evaluation](https://modal.com/apps/ansh251/main/ap-wZZ5acpnSDGGx8WMIwgEIM)

## Measured results

Counts show MySQL result matches. The original-panel and zero-panel columns
have different denominators. The matching-original column uses the exact
576 questions from the zero panel.

| Run | Low / 1,343 | Medium / 973 | High / 745 | Original panel / 3,061 | Zero panel / 576 | Matching original / 576 |
|---|---:|---:|---:|---:|---:|---:|
| Pretrained initializer | 0 | 0 | 0 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| B, trace-only pilot | 942 | 556 | 334 | 1,832 (59.85%) | — | — |
| **B, reference** | **958** | **583** | **348** | **1,889 (61.71%)** | **343 (59.55%)** | **335 (58.16%)** |
| A | 958 | 570 | 350 | 1,878 (61.35%) | 333 (57.81%) | 332 (57.64%) |
| C | 850 | 474 | 279 | 1,603 (52.37%) | 297 (51.56%) | 279 (48.44%) |

| Run | SQL examples | Abstention examples | Chat examples | SQL input tokens | Abstention input tokens | Chat input tokens |
|---|---:|---:|---:|---:|---:|---:|
| B, trace-only pilot | 37,853 | 1,971 | 0 | 7,672,187 | 327,918 | 0 |
| B, reference | 41,575 | 2,138 | 0 | 7,645,104 | 355,017 | 0 |
| A | 43,529 | 0 | 0 | 8,000,050 | 0 | 0 |
| C | 21,563 | 1,149 | 4,047 | 3,963,861 | 189,250 | 3,847,941 |

![Validation loss by processed tokens for mixtures A, B and C](validation_loss.svg)

The chart shows unsmoothed validation loss at the logged checkpoints on
the common eight-prompt low-thinking slice. There are six measured points
per run. The loss axis is logarithmic. [Training metrics CSV](training_metrics.csv)

On the paired zero panel, switching to zero fixed 70 answers and broke 62
for B. It fixed 65 and broke 64 for A, and fixed 78 and broke 60 for C.

### Paired thinking-budget diagnostic on the trace-only pilot

The original low, medium, and high groups contain different questions.
To measure instruction changes on the same input, we sampled 96
questions per group with seed 42 and changed only the instruction.

| Original group | Asked for low | Asked for medium | Asked for high |
|---|---:|---:|---:|
| Low | 69/96 | 62/96 | 61/96 |
| Medium | 58/96 | 57/96 | 52/96 |
| High | 42/96 | 37/96 | 39/96 |
| **Total** | **169/288** | **156/288** | **152/288** |

The original high group was hardest under every instruction. Its gold SQL
contained joins on 19.7% of questions, compared with 13.9% for medium and
2.7% for low. Reweighting low to high's seven source complexity categories
reduced its accuracy from 70.14% to 62.44%. On identical questions, moving
from low to high fixed 23 answers and broke 40. Median generated trace
lengths were 45.5, 68.5, and 90 tokens. Only one high response reached the
output limit, and only three of the 40 low-to-high regressions added a join.
[Paired generation](https://modal.com/apps/ansh251/main/ap-ZnrCgJftv4ObYCpgculm3G) ·
[Paired scoring](https://modal.com/apps/ansh251/main/ap-hKsesl86aD93OcnmTVRuUo)

## Explanation and limitations

Restoring direct-answer supervision in B was associated with 57 additional
matches on the full panel. A and B differed by only 11 matches. C used
15.12% of its examples and 48.09% of its input tokens on chat, leaving it
with about 52% of B's SQL token exposure. Reduced SQL exposure is a
plausible contributor to C's result, alongside the change in training targets.

Each run used one seed. This comparison measured SQL execution, and it leaves
chat quality and abstention behavior open. A single fixture can give the
same result for different SQL semantics. The eight prompts used for loss
monitoring are included in the full panel.

## Next experiment

Measure forgetting before and after a switch to high-only SQL, using the
same held-out questions and scoring rules for both checkpoints.

[Trace-only training](https://modal.com/apps/ansh251/main/ap-DwSsKMvTLGsoNHV73hgpeB) ·
[Trace-only scoring](https://modal.com/apps/ansh251/main/ap-MwxJB7d1hanyv6oFAxiyy9) ·
[B training](https://modal.com/apps/ansh251/main/ap-wyfAN8lwEdlmtXZDRoQxsH) ·
[B evaluation](https://modal.com/apps/ansh251/main/ap-1XK2Vu9lRpuxINUXQGjals) ·
[A and C](https://modal.com/apps/ansh251/main/ap-rz6Wntzpx8n6pSDCCry0FY)
