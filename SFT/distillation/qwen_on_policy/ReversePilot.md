# On-policy reverse KL with the shared teacher prompt pilot record

## Question

With the same Qwen Coder student, teacher, and on-policy rollout procedure,
how does reversing the KL direction affect SQL execution, format, and
reasoning-length adherence?

## Prediction

Reverse KL puts more weight on tokens that the student already considers
likely and penalizes those the teacher considers unlikely. It could
concentrate the student on a narrower set of teacher-supported answers.
Whether that helps SQL accuracy or preserves format is a measured question.
Training loss values from forward and reverse KL are different objectives.

## Controlled settings

The run starts from `qwen-common-teacher-250k-v1`, the same format-trained
student as the [forward-KL pilot](ForwardPilot.md). Its settings match
the forward-KL run except for the KL direction. The reporting baseline is
the original Qwen2.5-Coder-0.5B-Instruct model.

| Setting | Value |
|---|---|
| Teacher | Frozen Qwen2.5-Coder-7B-Instruct with the [shared format instruction and examples](../qwen_off_policy_forward_kl/teacher_prompt.py) |
| Student input | Question, schema, and requested budget |
| Rollouts | Fresh student answers, sampled at temperature 1, no top-k or top-p restriction, 512 new-token cap |
| Data | Round-robin SQL examples from zero, low, medium and high training pools |
| Loss | Reverse KL from the student distribution to the teacher distribution at the same student-generated answer positions |
| Training | 250K student input tokens, batch target 8,192, AdamW peak 0.00002, decay 0.01, clip norm 1, seed 42 |
| Pilot evaluation | Same 32 held-out questions under each of four budgets as forward KL |

## Measured results

Reverse KL completed 250,009 additional input tokens across 31 updates.
The baseline below is the same original Qwen2.5-Coder-0.5B-Instruct
checkpoint reported in the off-policy and on-policy forward takeaways.
[Original student baseline](../qwen_off_policy_forward_kl/common-teacher-comparison.json)

| Budget | SQL correct baseline → reverse | Length baseline → reverse | Format baseline → reverse | SQL correct with forward KL |
|---|---:|---:|---:|---:|
| Zero | 14/32 → 23/32 | 32/32 → 32/32 | 0/32 → 32/32 | 25/32 |
| Low | 19/32 → 23/32 | 0/32 → 32/32 | 0/32 → 32/32 | 23/32 |
| Medium | 19/32 → 21/32 | 0/32 → 32/32 | 0/32 → 32/32 | 22/32 |
| High | 18/32 → 23/32 | 0/32 → 32/32 | 0/32 → 32/32 | 23/32 |
| All prompts | 70/128 → 90/128 | 32/128 → 128/128 | 0/128 → 128/128 | 93/128 |

Median reasoning lengths after reverse KL were 0, 19, 21, and 23 tokens.
The raw comparison keeps the off-policy initializer scores and paired
transitions. Reverse KL improved on the original baseline by 15.63
percentage points in SQL accuracy. Forward KL answered three more prompts
correctly in this pilot. Both met format and length on all 128 prompts.

| Training rollouts | Sampled | Passed format | Passed length | Hit 512-token cap |
|---|---:|---:|---:|---:|
| Zero | 404 | 404 | 404 | 0 |
| Low | 404 | 397 | 398 | 1 |
| Medium | 404 | 398 | 399 | 1 |
| High | 403 | 399 | 399 | 0 |

Training took 12 min 30 sec on an L40S, including 8 min 24 sec sampling
rollouts. It peaked at 24.61 GiB. The run took 15 min 29 sec end to end.
The training and new evaluation GPU time corresponds to about $0.43 at
[Modal list prices](https://modal.com/pricing), excluding CPU, memory and
billing adjustments. The forward and reverse first batches matched in the
reported input and target counts and per-budget rollout metrics.
[Paired scores](reverse-comparison.json) · [Training history](reverse-train-summary.json) ·
[Modal run](https://modal.com/apps/ansh251/main/ap-AS5VZMNayrLSz8fzcZiZfT)

## Explanation

The student produces the response. The teacher receives the same response
prefix plus the teacher-only examples. The run computes the probability
comparison directly over shared token IDs. Malformed rollouts are kept.
A rollout that hits its length cap contributes its actual generated tokens.

## Limitations

The pilot uses 32 unique held-out SQL questions and one training seed. The
original student baseline reflects the combined offline and online training
stages. The forward and reverse checkpoints can be compared directly here
because they start from the same off-policy checkpoint and use the same
rollout settings.

## Follow-up and open question

The [full comparison](FullReverseTakeaways.md) used a fresh 2M
off-policy initializer for both directions. It evaluated 3,061 main
questions and 576 separate zero-budget prompts. The 128 prompts here
were a development check. Repeating the full comparison across seeds
would test whether the observed budget differences persist.
