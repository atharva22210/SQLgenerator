# Full off-policy and on-policy forward KL results

## Question

How well do the two full forward-KL checkpoints answer the original
3,061 held-out SQL queries, and do they retain the requested response format
and thinking-length limits?

## Prediction

The shared format prompt should preserve the format transfer observed in
the earlier development checks. Fresh student prefixes may improve
execution and budget adherence after the off-policy stage. The experiment
measures the effect of adding that stage to the completed off-policy model.

## Controlled settings

Both stages use pinned Qwen Coder 0.5B Instruct, the same frozen Qwen Coder
7B teacher, and the same shared teacher-only instruction and examples. The
student receives the ordinary user prompt. Off-policy forward KL starts
from the original student and scores saved answer prefixes. On-policy
forward KL starts from the completed off-policy checkpoint and scores
fresh student prefixes. Each stage uses 2M additional student input tokens
and all four training budgets. See the [full run record](FullSeries.md).

All scores below use the original frozen SFT fixtures and prompts,
greedy decoding, and the shared MySQL judge. The original 576 zero-budget
queries are evaluated separately.

## Measured results

| Budget | Original student SQL | Off-policy forward KL SQL | On-policy forward KL SQL |
|---|---:|---:|---:|
| Low | 1,020/1,343 (75.95%) | 1,192/1,343 (88.76%) | 1,223/1,343 (91.06%) |
| Medium | 651/973 (66.91%) | 790/973 (81.19%) | 824/973 (84.69%) |
| High | 440/745 (59.06%) | 581/745 (77.99%) | 626/745 (84.03%) |
| Main panel | 2,111/3,061 (68.96%) | 2,563/3,061 (83.73%) | 2,673/3,061 (87.32%) |
| Zero, separate subset | 197/576 (34.20%) | 491/576 (85.24%) | 495/576 (85.94%) |

| Setting | Original format / length | Off-policy format / length | On-policy format / length |
|---|---:|---:|---:|
| Main panel | 0/3,061 / 0/3,061 | 3,053/3,061 / 3,052/3,061 | 3,049/3,061 / 3,049/3,061 |
| Zero | 0/576 / 574/576 | 575/576 / 575/576 | 575/576 / 575/576 |

The full result file preserves format and length counts for every budget.
Median reasoning length after off-policy vs. on-policy training was
16 vs. 14 tokens for low, 23 vs. 19 for medium, and 47 vs. 27 for high.

| Training | Student input tokens | Updates | Training time | Peak allocated GPU memory |
|---|---:|---:|---:|---:|
| Off-policy forward KL | 2,000,164 | 242 | 27 min 02 sec | 24.68 GiB |
| On-policy forward KL | 2,000,122 | 242 | 1 hr 41 min 35 sec | 24.75 GiB |

On-policy rollout generation took 1 hr 12 min 12 sec of the training time.
[Full metrics and timings](full-forward-results.json) ·
[Original baseline](full-original-baseline.json) ·
[Full forward evaluations](https://modal.com/apps/ansh251/main/ap-3ualLuvyV96t8vYvORzLrk)

![Full Qwen training curves including the parallel reverse-KL comparison](training-loss.png)

The first two panels correspond to this report. The third starts from
the same off-policy weights as the second. Each panel has a separate
loss scale. [How to read these curves](FullSeries.md)

## Explanation

The off-policy model gained 452 correct queries over the original student
on the main set. Continuing with on-policy forward KL added a net 110
correct queries, including 45 on high-budget requests. Format and length
remained above 99.6% on the main set. The on-policy checkpoint used shorter
median reasoning in each nonzero budget.

## Limitations

The two stages are sequential. The on-policy checkpoint has twice the
additional student input tokens of the off-policy checkpoint. An
equal-budget off-policy continuation from the same initializer would be
needed to isolate the effect of using student-generated prefixes. One
training seed and one fixture set limit generalization claims.

## Next experiment

The [reverse KL comparison](../qwen_on_policy/FullReverseTakeaways.md) tied forward KL at 2,673 matches. A second fixed-answer stage would help isolate the effect of fresh prefixes.
