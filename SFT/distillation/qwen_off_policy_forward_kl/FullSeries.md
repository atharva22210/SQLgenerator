# Full Qwen distillation comparison

Complete 2M additional student input tokens per stage and evaluate all
checkpoints on the original SFT panel before starting the 50M self-distillation
pilot.

| Stage | Starting student | Answer prefixes | Loss |
|---|---|---|---|
| Off-policy forward KL | Original Qwen2.5-Coder-0.5B-Instruct | Fixed saved SQL answers | Forward KL |
| On-policy forward KL | Completed 2M off-policy checkpoint | Fresh answers from the current student | Forward KL |
| On-policy reverse KL | Same completed 2M off-policy checkpoint | Fresh answers from the current student | Reverse KL |

Use all four SQL budgets in a round-robin example sampler. The 7B teacher is
frozen and gets the [same shared format prompt](teacher_prompt.py) as the
pilots. The student gets the ordinary user prompt throughout. The two
on-policy runs are independent and use the same sampling settings. Comparing
either on-policy result with the original baseline shows the combined two
training stages. An equal-budget off-policy continuation from the same
initializer would isolate the effect of changing the source of prefixes.

## Full evaluation

Use the archived SFT prompt and fixture files in
`/vol/sft/evaluations/qwen-c200-zero-8m-val-576-v2`. The main SQL set comprises
1,343 low, 973 medium, and 745 high prompts, for 3,061 total. The 576 paired
zero-budget prompts are reported separately. Preserve each archived prompt,
reference SQL, fixture, and reasoning cap. Score the original Qwen 0.5B
Instruct baseline and all three trained checkpoints with the same ordinary
prompt, greedy settings, and MySQL judge. Report SQL accuracy, format
adherence, and reasoning-length adherence by budget.

## Status

All three full 2M runs and their evaluations have completed. The original
student baseline also completed on the same prompts and fixtures.

- [Full forward-KL takeaways](FullForwardTakeaways.md)
- [Full reverse-KL takeaway and three-way comparison](../qwen_on_policy/FullReverseTakeaways.md)
- [Full results, checkpoint paths, and timings](full-series-results.json)
- [Modal run](https://modal.com/apps/ansh251/main/ap-ODzO5616CSyV1jCz9aemIf)

The subsequent [50M experiments](../self_distillation/README.md) used a separate model and training recipe.

## Pilot records

- [Off-policy shared teacher prompt](SharedTeacherPilot.md)
- [On-policy forward KL](../qwen_on_policy/ForwardPilot.md)
- [On-policy reverse KL](../qwen_on_policy/ReversePilot.md)

These are small checks of the training and evaluation path. The completed full runs are linked above.
