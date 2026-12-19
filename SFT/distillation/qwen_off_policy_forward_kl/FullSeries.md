# Full Qwen distillation comparison

The 0.5B Qwen student learned from a frozen 7B Qwen teacher. Both use
the same token IDs, so their next-token probabilities can be compared
directly. First we trained the student on saved answers. We then copied
that checkpoint into two independent runs to test the direction of KL.

**What changed?** The original model solved 2,111 of 3,061 questions.
The first stage raised that to 2,563. Both continuations reached 2,673.
The tie hides different results by reasoning budget.

![Greedy SQL accuracy by Qwen checkpoint and budget](execution.png)

The main bar combines low, medium and high according to their question
counts. Zero uses a separate panel. SQL can be extracted from an answer
that lacks the requested tags, so a model can execute correct SQL while
failing the format check.

## Checkpoint lineage

| Stage | Starting student | Answer prefixes | Loss |
|---|---|---|---|
| Off-policy forward KL | Original Qwen2.5-Coder-0.5B-Instruct | Fixed saved SQL answers | Forward KL |
| On-policy forward KL | Completed 2M off-policy checkpoint | Fresh answers from the current student | Forward KL |
| On-policy reverse KL | Same completed 2M off-policy checkpoint | Fresh answers from the current student | Reverse KL |

The sampler cycled through all four SQL budgets. The 7B teacher is
frozen and gets the [same shared format prompt](teacher_prompt.py) as the
pilots. The student gets the ordinary user prompt throughout. The two
on-policy runs are independent and use the same sampling settings. Comparing
either on-policy result with the original baseline shows the combined two
training stages. An equal-budget off-policy continuation from the same
initializer would isolate the effect of changing the source of prefixes.

## What the optimizer saw

![Training KL for the three full stages](training-loss.png)

Each panel starts its token counter at zero. Each thin line shows 242
updates. The darker line averages the latest ten. Read each vertical scale
separately. Fixed prefixes come from saved answers. Fresh prefixes include
the student’s own errors and change as training proceeds.

- On fixed answers, forward KL fell from 0.4280 to 0.0798 nats per answer
  token, comparing the first and last ten updates.
- With fresh answers, forward KL went from 0.2547 to 0.1334. The teacher
  weights the possible next tokens in this loss.
- Reverse KL went from 0.1922 to 0.1187. Here the student weights those
  possibilities. Its smaller final value cannot establish superior accuracy.

Both directions use the same already-written student tokens. Choosing
who generates the prefix and choosing the KL direction are separate decisions.
The two fresh-answer runs used about 72 and 59 minutes respectively just
for generation. [History sources](../Figures.md) · [Timing comparison](../qwen_on_policy/FullReverseTakeaways.md)

## Full evaluation

We used the archived SFT prompt and fixture files in
`/vol/sft/evaluations/qwen-c200-zero-8m-val-576-v2`. The main SQL set comprises
1,343 low, 973 medium, and 745 high prompts, for 3,061 total. The 576 paired
zero-budget prompts are reported separately. We kept each archived
prompt, reference SQL, fixture and reasoning cap fixed across checkpoints.
The same greedy decoder settings and MySQL judge produced the results below.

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
