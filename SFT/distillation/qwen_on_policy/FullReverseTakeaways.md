# On-policy reverse KL on the full SFT evaluation

## Question

Does reversing the KL direction improve SQL execution, format, or length
adherence when both on-policy runs start from the same full off-policy
checkpoint?

## Prediction

Reverse KL could concentrate probability on fewer teacher-supported answers.
Whether that helps across the original evaluation budgets is a measured
question. On-policy generation is expected to dominate run time in both
directions.

## Controlled settings

Both on-policy runs start from the completed 2M-token shared-teacher
off-policy checkpoint. They use the same Qwen Coder 0.5B student, frozen Qwen
Coder 7B teacher, shared teacher-only format prompt, round-robin SQL
budget order, and rollout settings. Each processes 2M additional student
input tokens. The reporting baseline is the original Qwen Coder 0.5B Instruct
checkpoint. Prompt and fixture fingerprints match for all four evaluations.
[Full run settings](../qwen_off_policy_forward_kl/FullSeries.md)

## Measured results

| SQL budget | Original student | Off-policy forward KL | On-policy forward KL | On-policy reverse KL |
|---|---:|---:|---:|---:|
| Low | 1,020/1,343 | 1,192/1,343 | 1,223/1,343 | 1,229/1,343 |
| Medium | 651/973 | 790/973 | 824/973 | 836/973 |
| High | 440/745 | 581/745 | 626/745 | 608/745 |
| Main panel | 2,111/3,061 | 2,563/3,061 | 2,673/3,061 | 2,673/3,061 |
| Zero, separate subset | 197/576 | 491/576 | 495/576 | 494/576 |

| Panel and metric | Original student | Off-policy forward KL | On-policy forward KL | On-policy reverse KL |
|---|---:|---:|---:|---:|
| Main format | 0/3,061 | 3,053/3,061 | 3,049/3,061 | 3,054/3,061 |
| Main length | 0/3,061 | 3,052/3,061 | 3,049/3,061 | 3,054/3,061 |
| Zero format | 0/576 | 575/576 | 575/576 | 576/576 |
| Zero length | 574/576 | 575/576 | 575/576 | 576/576 |

Reverse KL processed 2,000,150 student input tokens in 242 updates on one
L40S. Training took 1 hr 29 min 50 sec, including 59 min 19 sec of rollout
generation. Peak allocated GPU memory was 24.75 GiB. Full greedy generation
on the L4 took 2 min 57 sec. Forward KL took 1 hr 41 min 35 sec to train,
including 1 hr 12 min 12 sec of rollout generation.
[Full metrics and timings](../qwen_off_policy_forward_kl/full-series-results.json)

![Qwen execution accuracy across the full series](../qwen_off_policy_forward_kl/execution.png)

Read the green and orange bars as a matched comparison. The blue bar
is their shared starting point. [Training histories](../qwen_off_policy_forward_kl/FullSeries.md)

## Explanation

On the main panel the two on-policy checkpoints tied at 87.32% SQL execution.
Reverse KL gained six correct results at low and 12 at medium relative to
forward KL, and lost 18 at high. Reverse KL met format and length on five
more main-panel outputs and one more zero output. Its shorter runtime
coincided with less time spent generating fresh answers.

## Limitations

The equal overall counts do not imply that the checkpoints answered the
same questions correctly. The pilot rankings did not reproduce on the full
main panel. This is a one-seed comparison on the established fixture set.
A same-start fixed-prefix continuation would be needed to isolate the
effect of adding on-policy training versus adding more training.

## Follow-up and open question

The tie leaves open whether either direction has a stable advantage by
budget. A matched repeat across seeds would test that. The subsequent
[50M self-training study](../self_distillation/README.md) starts from
a different student and answers a separate question.
