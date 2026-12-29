# 1F · How much room does an answer need?

## Question and prediction

Could a budget-specific total token limit protect the end of a batch from unusually long answers? We expected rare lengthy failures to drive the tail. We wanted to preserve every observed correct answer.

## Controlled settings

[Reference and answer audit](https://modal.com/apps/rl-exp/main/ap-jR2m1qYc0J7hAdJd8JRLXJ) using the frozen student tokenizer. [Code](lengths.py) and [local deidentified measurements](../../../../artifacts/rl/1f/diagnostics/lengths.json). Only training examples in the current pool were eligible. Reference SQL covers all 1,481 questions. The archived sample covers 4,096 answers, 1,024 per budget. The archive here is a subset of possible prompt and budget combinations. Body length excludes EOS.

## Measured results

| Tokens | Median | P90 | P95 | P99 | Maximum |
|---|---:|---:|---:|---:|---:|
| Reference SQL | 25 | 45 | 60 | 98 | 129 |
| SQL from correct answers | 27 | 37 | 42 | 50 | 78 |
| Correct answer including reasoning and formatting | 100 | 138 | 149 | 183 | 315 |

Of 4,096 samples, 1,030 were correct, 3,039 incorrect and 27 unavailable. Four hit 1,536 and all four scored zero. For each budget, count a hit if the observed body plus EOS exceeds the proposed cap.

| Budget | Thinking allowance | Total limit | Longest correct body | Historical hits | Correct hits |
|---|---:|---:|---:|---:|---:|
| Zero | 0 | 256 | 69 | 3 | 0 |
| Low | 55 | 311 | 146 | 1 | 0 |
| Medium | 79 | 335 | 164 | 2 | 0 |
| High | 512 | 768 | 315 | 3 | 0 |

## Explanation

We chose a shared allowance of 256 tokens for SQL, wrappers and EOS, leaving 127 tokens above the longest reference. The model controls how it divides the total. This is a whole-answer cap, so it cannot force compliance with a separate thinking limit.

All nine historical hits scored zero. Keep incomplete answers in the original group with zero reward. A complete tagged SQL answer reaching the cap can still earn credit if it verifies. With a mix of correct and incorrect answers, a zero gets a negative relative advantage. An all-zero group provides no relative preference. There is no additional length penalty.

## Limitations

This retrospective check used the same data to choose and evaluate limits. It cannot guarantee that future correct answers will fit. New sampling schedules may change answers. The historical flags do not establish how many seconds a lower limit saves.

## Next experiment

Monitor cap hits by budget, verified correct answers at the cap, incomplete responses and measured generation time during the ten-update profile.
