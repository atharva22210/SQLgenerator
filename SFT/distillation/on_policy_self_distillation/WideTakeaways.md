# Does a wider training pool help at 2M tokens?

## Question and prediction

Does drawing fresh questions remove the loss seen after repeated visits to
1,024 prompts? If repetition drove the drop, main accuracy should beat
59.92%, with fewer low-budget losses. The starting SFT scored 61.06%.

## Controlled settings

[Training code](train.py) uses the same initialization, frozen teacher,
schema pruning, 2M schedule, A10 and 16 draws per budget per update.
[Panel preparation](../self_distillation/pilot.py) considers all training
sources, assigns one budget per question and keeps the existing reference
and 2,048-token prompt checks. Shuffle each budget without replacement
until it wraps. W&B is disabled.

## Measured results

[Modal run](https://modal.com/apps/ansh251/main/ap-SUf3nMHNVO7kL4EqB7JpkZ)
prepared 39,659 of 39,755 questions. The combined preparation checks
excluded 96. Pruning left 16,168 prompts unchanged. The eligible pool has
23,491 questions (5,893 zero, 5,544 low, 5,845 medium, 6,209 high).

Training took 58 min 02 sec on one A10. The [saved run](forward-kl-wide.json)
visited 10,944 distinct questions in 171 updates and 2,008,313 input tokens.
That is 27.5% of published questions. Total elapsed time was 73 min 17 sec.

| Panel | SFT | Capped 2M | Wide 2M | Wide gains / losses vs SFT |
|---|---:|---:|---:|---:|
| Main | 1,869 | 1,834 | 1,846 | 199 / 222 |
| Low | 967 | 934 | 962 | 78 / 83 |
| Medium | 566 | 558 | 564 | 66 / 68 |
| High | 336 | 342 | 320 | 55 / 71 |
| Zero, separate | 324 | 337 | 324 | 30 / 30 |

![Wide run forward KL, schedule, gradients and truncations](training-wide.png)
![Fixed panel KL and net matches](diagnostics.png)

## Explanation and limitations

Main accuracy rose from 59.92% to 60.31%, below SFT at 61.06%.
Low recovered 28 matches versus capped training, medium recovered six
and high lost 22. The original low-budget drop diminished, but widening
alone did not restore overall performance. One seed and a different mix
of questions limit causal claims.

Across main-panel flips, execution failures accounted for 104 losses and
65 gains. Runnable wrong answers accounted for 113 losses and 129 gains.
Missing SQL accounted for five on each side. These counts describe the
incorrect side of each flip. They exclude queries that stayed incorrect.

## Next experiment

Group execution errors by database message, especially on medium and high.
Check whether identifiers are absent from the full schema, whether pruning
removed needed context, or whether syntax failed. Only prioritize changing
the schema hint if the errors implicate schema choices.
