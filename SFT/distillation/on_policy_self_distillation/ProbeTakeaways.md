# Does the student match the teacher on unseen prompts?

## Question and prediction

If the student only memorized the small panel, held-out forward KL might
stay flat or rise as training KL falls.

## Controlled settings

[Probe code](probe.py) fixes 128 training and 128 held-out prompts,
32 per budget per split, with changed schemas. Replay identical SFT answer
tokens at each checkpoint, including mistakes. For each token, compare the
frozen pruned teacher and full-schema student on the same preceding answer
tokens. Sum full-distribution forward KL and divide by answer token count.
Training uses archived first attempts and validation uses greedy outputs.

## Measured results

| Student | Original training panel KL | Held-out KL | Main accuracy |
|---|---:|---:|---:|
| Initial SFT | 0.02378 | 0.02995 | 61.06% |
| 250K screen | 0.01763 | 0.02488 | 62.20% |
| Capped 2M | 0.00790 | 0.02066 | 59.92% |
| Wide 2M | 0.01543 | 0.01967 | 60.31% |

The training column always uses the original capped panel. Wide training may never have visited those particular IDs.

![Fixed-prefix KL and paired accuracy changes](diagnostics.png)

[Probe IDs and token counts](sqlgen-probe.json) · [Full accuracy and training plots](FullForwardKLTakeaways.md)

## Explanation and limitations

For capped 2M, KL fell about 67% on training and 31% on held-out prefixes. The student
learned some teacher behavior beyond seen prompts. Better imitation still
coincided with fewer correct queries. The teacher can favor a wrong answer,
and small probability changes can change the entire greedy continuation.
These measurements cannot distinguish those explanations. The decoding
difference confounds the absolute train–validation gap. The 250K and 2M schedules
were separate runs, so these endpoints cannot locate when accuracy peaked.

## Next experiment

The [wider run](WideTakeaways.md) had the lowest held-out KL but still trailed SFT. Inspect its execution errors next.
Select checkpoints by held-out execution accuracy even when KL keeps falling.
