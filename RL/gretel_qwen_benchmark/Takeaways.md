# Final benchmark of the 50M text-to-SQL model on Gretel

**Our 50M model led Qwen2.5-Coder-0.5B-Instruct by 4.19 percentage points
in Pass@1 on held-out Gretel questions** (49.03% versus 44.84%) after we
removed enclosing Markdown fences from Qwen answers. We left the SQL unchanged.

## Question

After pretraining from scratch, supervised fine-tuning (SFT) and one cycle
of Gretel-only GRPO, how often does one sampled answer from our model
execute correctly compared with Qwen2.5-Coder-0.5B-Instruct?

## Prediction

We expected Qwen's broader exposure to code might give it an advantage.
Our model had practiced the particular Gretel task and thinking-budget format.

## Controlled settings

We reused the [final update 76 evaluation](https://modal.com/apps/rl-exp/main/ap-WKDKLf0Qyw21n7KmjT6nY0) and
generated fresh answers from the [pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/tree/ea3f2471cf1b1f0db85067f1ef93848e38e88c25).
The panel contains 167 held-out Gretel questions from **RL validation**.
Each appears with zero, low, medium and high thinking budgets. Both models
received the same user text, including budget, schema and question. Qwen
used its native chat template and the [existing MySQL-only system instruction](../qwen05b_baseline/common.py).

Each model sampled eight answers per pair at temperature 1, top-p 1 and
unrestricted top-k. Response caps were 256, 311, 335 and 768 tokens,
respectively, in a 4,096-token context. Both used the same validation seeds,
MySQL fixtures, order-aware result checks and truncation rules. Pass@1 is
the fraction of all draws that passed. Pass@8 is the fraction of pairs
with at least one success. We score raw responses first.

## Measured results

**Our 50M model had higher single-answer accuracy at every budget.
Qwen solved more question–budget pairs at least once in eight draws.**
Every draw received a verdict. Qwen generation took 171 seconds on one A10,
excluding startup and CPU verification. Fourteen Qwen draws hit the response cap.

| Full RL validation panel | Correct draws | Pass@1 | Pairs solved at least once | Pass@8 |
| --- | ---: | ---: | ---: | ---: |
| Qwen, raw | 2,157 / 5,344 | 40.36% | 504 / 668 | 75.45% |
| Qwen, single Markdown fence removed | 2,396 / 5,344 | 44.84% | 509 / 668 | 76.20% |
| **50M after GRPO** | **2,620 / 5,344** | **49.03%** | 484 / 668 | 72.46% |

| Budget, 1,336 draws each | Qwen, raw | Qwen, fence removed | 50M after GRPO |
| --- | ---: | ---: | ---: |
| Zero | 43.26% | 46.41% | 50.00% |
| Low | 38.47% | 43.49% | 49.25% |
| Medium | 39.97% | 45.21% | 49.25% |
| High | 39.75% | 44.24% | 47.60% |

Removing only a single enclosing Markdown fence recovered 239 Qwen answers
without editing SQL. The observed 50M lead fell from 8.66 to 4.19 percentage
points. Paired 95% bootstrap intervals were +2.62 to +14.43 points for raw
output and −1.72 to +9.90 after fence removal. We resampled 167 questions
10,000 times with all their budgets together. The second interval includes
zero, so the evidence for an advantage on SQL content alone is weaker.
These intervals describe question variation within this panel.

On the historical 667-pair subset, the equivalent Pass@1 scores were
40.40% for Qwen, 44.87% after fence removal and 49.10% for our model.

### What training changed

For comparisons to SFT-1, one low-budget pair lacked a historical verdict.
The following table uses 667 matched pairs, or 5,336 draws per checkpoint.

| Thinking budget | Pairs | SFT-1 Pass@1 | Final Pass@1 | Gain in points |
| --- | ---: | ---: | ---: | ---: |
| Zero | 167 | 39.90% | 50.00% | +10.10 |
| Low | 166 | 40.51% | 49.55% | +9.04 |
| Medium | 167 | 36.45% | 49.25% | +12.80 |
| High | 167 | 33.61% | 47.60% | +14.00 |
| **All** | **667** | **37.61%** | **49.10%** | **+11.49** |

## Explanation

GRPO produced 613 more correct draws on this matched panel. Pass@8 rose
from 69.87% to 72.56%, a net gain of 18 pairs. The clearest improvement
was in how reliably one draw succeeded. More thinking budget did not
consistently improve accuracy, even though the high-budget group gained
the most from training.

## Limitations

This is a comparison of two deployed prompt formats on one validation
distribution. The models have different tokenizers and training histories.
A given cap allows different amounts of text, and Qwen may interpret the
budget labels differently. We have one training seed. The experiment cannot
establish general text-to-SQL ability, isolate the effect of model size, or
show that removing ShopSQL caused the full training gain.

## Next experiment

This concludes the project. If revisited, test transfer on a separately
held-out source with matched SQL operations and unfamiliar schemas.

## Run record

- [Gretel training and final evaluation](https://modal.com/apps/rl-exp/main/ap-WKDKLf0Qyw21n7KmjT6nY0)
- [Qwen generation](https://modal.com/apps/rl-exp/main/ap-CZhRMpenOd2sQtC5u0nrn8)
- [MySQL verification](https://modal.com/apps/rl-exp/main/ap-R2psBFma0qm41ox10HE9kO)
- Private volume `sqlgen-sft-data` under `/rl_experiments/gretel-qwen-20261231-v1`.
  The local report reads the archived Gretel run and corrected historical
  rewards under `artifacts/rl`. The generation command reuses completed shards.

```sh
.venv/bin/modal run --detach -m RL.gretel_qwen_benchmark.inference
.venv/bin/modal run --detach -m RL.gretel_qwen_benchmark.score::score
.venv/bin/python -m RL.gretel_qwen_benchmark.report
```
