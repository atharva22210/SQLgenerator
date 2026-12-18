# Two-million-token on-policy forward KL

## Question

Does the held-out gain from the 250K-token screen persist when the same
pruned-schema forward KL recipe trains for 2M student input tokens?

## Prediction

The [short screen](ForwardKLTakeaways.md) gained 35 matches on the main
held-out panel. We expect some gain could persist, with uncertainty about
whether more updates improve or erode it.

## Controlled settings

Start both models from the original 50M SFT checkpoint. Keep the frozen
pruned-schema teacher, full-schema student prompts, prompt pool, sampling
settings, forward KL, and seed from the short screen. Set the warmup
and cosine schedule for 2M student input tokens from the start. End at
the first complete update that meets the token target. Run one A10 for
training and reuse the full held-out greedy MySQL evaluation for the
starting and trained checkpoints.

## Measured results

The run finished at 2,001,369 student input tokens and 172 updates.
Training took 46 min 28 sec on one A10 and peaked at 4.31 GiB allocated.
W&B verified 172 scalar observations and 172 forward KL chart rows.
Forty training rollouts reached the generation cap.

| Held-out panel | Initial checkpoint | 250K screen | 2M run | 2M change vs. initial |
|---|---:|---:|---:|---:|
| Main, 3,061 prompts | 1,869 (61.06%) | 1,904 (62.20%) | 1,834 (59.92%) | −1.14 pp |
| Low, 1,343 prompts | 967 | 970 | 934 | −2.46 pp |
| Medium, 973 prompts | 566 | 575 | 558 | −0.82 pp |
| High, 745 prompts | 336 | 359 | 342 | +0.81 pp |
| Zero, 576 prompts | 324 (56.25%) | 335 (58.16%) | 337 (58.51%) | +2.26 pp |

The 2M run gained 198 and lost 233 SQL matches on the main panel.
On the separate zero panel, it gained 38 matches and lost 25. Main-panel
format passes were unchanged at 3,031. Length passes rose from 2,824
to 2,836. Zero-budget format and length passes each moved from 572 to 573.

[Aggregate results](forward-kl-2m.json) ·
[250K screen comparison](forward-kl-screen.json)

[Modal run](https://modal.com/apps/ansh251/main/ap-GgRQvyowsSeMWOjExQoiSc) ·
[W&B history](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sequential-behavioral-forgetting/runs/d1ba25881dca38bfae5dc4ac)

### Training history

![Forward KL, learning rate, gradient norm and capped rollouts](training-2m.png)

Each point uses the saved update history. KL is averaged over assistant
tokens in the current batch. The darker curve averages five consecutive
updates. The first learning rate is sampled at the end of the first batch.

### Held-out comparison

![Accuracy change by budget for the two KL runs and verified cross-entropy](accuracy.png)

Each bar is a separate run endpoint. The main panel combines low, medium
and high budgets. The [verified cross-entropy run](../self_distillation/FixedCrossEntropyTakeaways.md)
reached 63.38% on the same main panel. The figures are local PNGs.
Rebuild them from saved JSON using
`uv run --no-project --with matplotlib==3.10.8 python plot_training.py`
from this directory.

## Explanation

The 250K gain on the main panel did not persist at 2M. Low budget
accounted for 33 of the 35 net lost matches versus the initial checkpoint.
Zero and high budget gained matches versus initialization, although the
high-budget gain was smaller than in the short screen. Main-panel format
was flat and length adherence improved overall, so either metric alone
would have missed the SQL regression.

The two runs used the same prompt pool and the same initialization. The
2M target stretched the learning-rate schedule and exposed the student to
more passes through the fixed prompt pool, with fresh rollouts each time.
The endpoint comparison leaves open which contributed to the regression.

### What the training curve tells us

The prompt limit of 256 per budget in [the trainer](train.py) applied
to both runs. A pass through all 1,024 prompts took 16 updates. The long
run drew 11,008 fresh responses over 10.75 passes, compared with 1,408
responses over 1.375 passes in the screen. The verified cross-entropy
run used 12,068 distinct examples. The 2M comparison mixes changes in
prompt diversity, answer verification, batch size and objective.

Mean training KL fell from 0.0276 in the first pass to 0.0064 in the
tenth. The model became better at following the teacher on its own
sampled histories. The teacher had little measured advantage in the
[continuation test](ContinuationTakeaways.md). Matching that teacher
more closely can reward mistakes the models share. The current histories
cannot tell us whether teacher errors or repeated exposure mattered more.

At update 22, both runs had processed about 255K tokens. The long run
used a learning rate of 0.0002934, almost ten times the short run's
0.0000300. There is no held-out SQL observation at that point in the
long run. The different endpoints alone cannot establish a peak followed
by a fall within that run.

Update 169 had the only gradient norm above 1.0. Its pre-clipping norm
was 5.14, with two capped rollouts and KL of 0.0313. Clipping limited
the gradient norm to 1.0. We have no accuracy measurements immediately
before and after that update to attribute a score change to it.

## Limitations

This run uses one seed and the same prompt pool as the 250K screen.
The comparison with the original checkpoint measures the effect of the
training recipe as a whole. Fixture agreement measures behavior on the
held-out data.

## Next experiment

First compare the saved low-budget outputs across the three checkpoints.
Count losses by SQL execution error, wrong result and invalid format.
Inspect which filters, joins or aggregations changed in the lost queries.
This requires no additional training.

Then test the prompt cap alone. Repeat the 2M schedule with a larger
pool of changed-schema training questions, holding budget mix, batch size,
teacher, sampling and optimizer fixed. Evaluate both pool sizes at matched
token counts along the same schedule, including 250K, 500K, 1M and 2M.
Track greedy SQL accuracy and KL on fixed unseen prefixes alongside
training KL. A growing train-to-unseen KL gap that shrinks with the larger
pool would support the repetition hypothesis. If unseen KL also falls
while SQL worsens, inspect the teacher's probabilities on verified SQL
before investing in further imitation.

See the [coverage audit](CoverageTakeaways.md), [paired SQL changes](RegressionTakeaways.md), [held-out KL](ProbeTakeaways.md) and [wider run](WideTakeaways.md).
