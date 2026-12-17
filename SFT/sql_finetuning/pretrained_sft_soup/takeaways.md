# Mixing 20% pretrained weights with 80% SFT weights

This fixed weight blend reduced aggregate SQL accuracy. Keep the unblended SFT
checkpoint as the reference for this task. No training was performed for the blend.

## Question

Can moving the filtered SFT model partway back toward its pretrained initializer
improve SQL correctness or four-attempt success?

## Prediction

The blend might reduce overspecialization, but could weaken SQL and formatting.
No numerical improvement was predicted. The user selected one 20/80 coefficient;
there was no coefficient search.

## Controlled settings

| Setting | Value |
| --- | --- |
| Formula | Each parameter = 0.2 × pretrained weight + 0.8 × SFT weight, in FP32 |
| SFT source | Filtered-high run with the original example sampler |
| Additional training tokens | 0; the source SFT run used 8,000,156 input tokens |
| Integrity checks | Matching architecture/keys/shapes, floating-point finite weights, source SHA-256 hashes and exact initializer ancestry |
| Saved output | Separate inference-only checkpoint; no inherited optimizer or sampler state |
| Greedy evaluation | Same 3,637 frozen prompts; vLLM BF16; 1,536-token cap; native/export parity |
| Sampled evaluation | Same 1,152 paired prompts; four attempts; temperature 0.8; top-p 0.95; existing batch seeds |
| Reasoning ceilings | Zero 0; low 55; medium 79; high 512 student tokens |

Sources on `ansh251/main/sqlgen-sft-data`:

- Pretrained: `/vol/pretrained/final-1fa2fb849cc2/raw_init.pt`.
- SFT: `/vol/sft/runs/qwen-filtered-high-original-sampler-8m-20261215-v1/latest.pt`.
- Blend: `/vol/sft/runs/qwen-pretrained20-original-sft80-20261215-v1/latest.pt`.

## Measured results

Parameter checks, native/export parity and the eight-prompt inference smoke
passed. All 3,637 greedy outputs and 4,608 sampled outputs were scored. The
original repository suite passed 327 tests with one skip. Actual W&B history
and all 24 comparison chart tables matched the saved points. The chart axis is
SFT weight (0.8 versus 1.0), not training tokens: a blend has no new learning curve.

| Greedy prompt group | N | Unblended SFT | 20/80 blend | Change, percentage points |
| --- | ---: | ---: | ---: | ---: |
| Low | 1,343 | 939 (69.92%) | 927 (69.02%) | -0.89 |
| Medium | 973 | 550 (56.53%) | 527 (54.16%) | -2.36 |
| High | 745 | 349 (46.85%) | 314 (42.15%) | -4.70 |
| All original | 3,061 | 1,838 (60.05%) | 1,768 (57.76%) | -2.29 |
| Zero | 576 | 324 (56.25%) | 314 (54.51%) | -1.74 |

Sampled rates use the paired panel, not the full greedy panel above.

| Paired group | N | SFT pass@1 | Blend pass@1 | SFT pass@4 | Blend pass@4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low | 192 | 58.59% | 56.38% | 77.60% | 77.08% |
| Medium | 192 | 48.83% | 44.79% | 68.23% | 68.23% |
| High | 192 | 37.24% | 30.21% | 59.38% | 53.12% |
| Zero | 576 | 48.57% | 47.61% | 64.58% | 65.80% |
| All paired | 1,152 | 48.39% | 45.70% | 66.49% | 65.97% |

| Other paired measurements | Unblended SFT | Blend |
| --- | ---: | ---: |
| Greedy accuracy on the same 1,152 prompts | 55.56% | 53.91% |
| Mean output tokens across four attempts per prompt | 361.50 | 372.94 |
| Sampled thinking-length adherence | 95.75% | 94.75% |

## Explanation

The blend lost 70 original-panel matches and 35 high-budget matches. Across all
3,637 prompts, runnability increased from 82.05% to 83.39% while correctness fell
from 59.44% to 57.24%. Producing more executable SQL did not mean producing more
correct SQL. Sampled pass@4 rose slightly for zero and fell for high; aggregate
pass@4 fell from 66.49% to 65.97%.

## Limitations

One coefficient and one SFT seed do not show that all blends are worse. Different
thinking groups contain different questions. Within a group the model comparison
is paired, but cross-group accuracy is not a causal effect of thinking length.
Fixture agreement is imperfect. Pass@4 requires extra computation and an oracle
and does not measure the model's ability to choose its best candidate.

## Next experiment

Keep the unblended source checkpoint. Testing a smaller pretrained coefficient
would be a new experiment, not an assumed fix. No further blend or training is
launched by this report.

## Sources and reproduction


- [Source SFT run](../filtered_original/takeaways.md).
- [Unsouped cached evaluation](../filtered_original/evaluation.json).
- [Ansh's interpolation helper](../../catastrophic_forgetting_mitigation/merging.py).
- [Modal blend/evaluation run](https://modal.com/apps/ansh251/main/ap-9SDd6nXWyzTY77sWPj55X9).
- [Verified W&B comparison](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sql-finetuning/runs/46imcsf5).

```sh
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m SFT.sql_finetuning.pretrained_sft_soup.run::run
.venv/bin/python -m unittest discover -s tests -p test_pretrained_sft_soup.py
```
