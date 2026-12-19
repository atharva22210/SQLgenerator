# On-policy forward KL with the shared teacher prompt pilot record

## Question

Does continuing from the format-trained Qwen Coder 0.5B checkpoint with
student-generated prefixes improve SQL execution or reasoning length while
preserving the response format?

## Prediction

The frozen 7B teacher should give feedback at prefixes that the student
actually encounters. We expect high format adherence to carry over from the
starting checkpoint. SQL execution and length adherence may improve, but
the existing student already did well on the small held-out panel.

## Controlled settings

| Setting | Value |
|---|---|
| Starting checkpoint | `qwen-common-teacher-250k-v1`, the completed [off-policy format pilot](../qwen_off_policy_forward_kl/SharedTeacherPilot.md) |
| Frozen teacher | Qwen2.5-Coder-7B-Instruct, revision `c03e6d358207e414f1eca0bb1891e29f1db0e242` |
| Student prompt | Ordinary budget, schema, and question, with no examples |
| Teacher prompt | [Same shared instruction and examples](../qwen_off_policy_forward_kl/teacher_prompt.py), followed by the student's user prompt |
| Training data | Round robin by example across zero, low, medium and high SQL prompts. Only prompts are read from the training rows. |
| Fresh answers | Current student, one sample per prompt, temperature 1, no top-k or top-p restriction, up to 512 new tokens |
| Training loss | Next-token forward KL at student-generated answer positions, with the teacher frozen |
| Training budget | 250K additional student input tokens, batch target 8,192, AdamW peak LR 0.00002, decay 0.01, gradient clip 1, seed 42 |
| Evaluation | Same 128 greedy prompts as the off-policy pilot, 32 held-out questions at each of the four budgets |

The student collects all rollouts for an optimizer update before the weights
change. It samples fresh responses after the update. The teacher scores
those exact tokens. Malformed generations remain in training. A sampled EOS
is scored and a capped rollout does not get an invented EOS. The starting
checkpoint's existing evaluation is reused on the matching panel.

## Measured results

The run completed 250,009 additional input tokens in 31 updates. The reporting
baseline is the original Qwen2.5-Coder-0.5B-Instruct checkpoint. It was measured
on the same 128 prompts with the same ordinary student prompt and MySQL judge.
[Original student baseline](../qwen_off_policy_forward_kl/common-teacher-comparison.json)

| Budget | SQL correct baseline → on-policy | Format baseline → on-policy | Length baseline → on-policy |
|---|---:|---:|---:|
| Zero | 14/32 → 25/32 | 0/32 → 32/32 | 32/32 → 32/32 |
| Low | 19/32 → 23/32 | 0/32 → 32/32 | 0/32 → 32/32 |
| Medium | 19/32 → 22/32 | 0/32 → 32/32 | 0/32 → 32/32 |
| High | 18/32 → 23/32 | 0/32 → 32/32 | 0/32 → 32/32 |
| All prompts | 70/128 → 93/128 | 0/128 → 128/128 | 32/128 → 128/128 |

This table measures the combined change from the original student through
off-policy training and then on-policy forward KL. The raw paired run retains
the off-policy initializer's scores so the training sequence can be audited.
Median reasoning lengths after on-policy forward KL were 0, 19, 21, and 22
tokens for zero, low, medium, and high. Length adherence measures compliance
with an upper limit and requires a nonempty thinking block for nonzero budgets.

| Training rollouts | Sampled | Passed format | Passed length | Hit 512-token cap |
|---|---:|---:|---:|---:|
| Zero | 370 | 348 | 363 | 4 |
| Low | 370 | 346 | 351 | 3 |
| Medium | 370 | 335 | 343 | 9 |
| High | 370 | 334 | 349 | 10 |

Training took 13 min 15 sec on one L40S. Sampling consumed 9 min 33 sec of
that time. Training peaked at 24.67 GiB. The run took 15 min 51 sec end to
end with the existing starting scores reused. Measured training and new
evaluation GPU time corresponds to about $0.46 at [Modal list prices](https://modal.com/pricing),
excluding CPU, memory, and billing adjustments.
[Paired scores](forward-comparison.json) · [Training history](forward-train-summary.json) ·
[Modal run](https://modal.com/apps/ansh251/main/ap-t0mV9FmMkXjaDUnAw6X16o)

## Explanation

The starting checkpoint already learned the format using fixed dataset
prefixes. This run changes the source of answer prefixes and continues
training. During rollouts, the format is requested by the ordinary budget
prompt and produced by the student without demonstrations. During scoring,
the teacher sees its fixed format examples plus the student's actual answer
history. It provides a probability distribution at each position.

## Limitations

The headline comparison folds together both training stages. A same-start,
equal-budget fixed-prefix continuation is still needed to isolate any benefit
of on-policy prefixes. The current pilot evaluates SQL only and uses one seed and 32 distinct
held-out questions. The user approved keeping this pilot check and requested
the existing 3,061-query SFT evaluation for the three checkpoints once all
are ready. The pilot is an early check, and the original evaluation is
required for the full comparison.

## Follow-up and open question

The [full comparison](FullReverseTakeaways.md) used a fresh 2M
off-policy initializer for both directions. It evaluated 3,061 main
questions and 576 separate zero-budget prompts. The 128 prompts here
were a development check. Repeating the full comparison across seeds
would test whether the observed budget differences persist.
