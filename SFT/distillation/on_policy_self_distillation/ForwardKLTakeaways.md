# On-policy forward KL with a pruned-schema teacher

## Question

Can the 50M SFT checkpoint improve its plain-prompt SQL execution accuracy
by learning from a frozen copy that sees a pruned schema while scoring the
student's fresh rollouts?

## Prediction

The earlier continuation comparison gave limited evidence that pruning
would help a teacher recover an already-started answer. We expected a
training signal on changed prompts, with an uncertain effect on held-out
SQL accuracy. A small KL loss alone would not settle the question.

## Controlled settings

- Initialize both native models from
  `qwen-filtered-high-token-share-8m-20261215-v1`. Keep the teacher frozen.
  The baseline uses the same starting checkpoint and original evaluation
  inputs, with the same MySQL verifier and decoding settings.
- Draw from existing training-only, reference-linked SQL questions. Retain
  up to 256 prompts per budget on which the table-and-column pruning rule
  changes the schema. Each screen update draws 16 prompts per budget.
- Copy the current student weights into a cached decoder before each
  update. Sample one answer per ordinary prompt with temperature 0.8 and
  top-p 0.95, keeping the emitted EOS or a 768-token response at the cap.
  Include failed and malformed rollouts. The teacher gets only the
  pruned-schema prompt and the same answer IDs.
- Use forward KL over the full shared vocabulary at each assistant
  position. Include reasoning, SQL, tags, and any generated EOS. Exclude
  prompt IDs and padding. Normalize over all scored response positions
  in the update. Use Muon with peak LR 0.0003, 3% input-token warmup,
  cosine decay, and gradient clipping at 1.0.
- Check two updates on one A10 before the 250,000-student-input-token
  screen. Check the saved loss history and chart data in W&B. The screen
  stops at the first complete update that meets the input-token target.
  Student generation at evaluation uses the full schema and no hint.
- Measure exact MySQL result matches, format, length, and truncation on the
  existing 3,061-example held-out nonzero-budget panel and separate
  576-example zero-budget panel.

## Measured results

The two-update smoke run consumed 6,170 student input tokens and peaked
at 2.36 GiB allocated on the A10. Both gradients were finite, student
weights changed, and teacher gradients were absent. The W&B API returned
both loss observations and a two-row chart table. The saved chart values
match the training history. The screen finished at 255,016 student input tokens across 22 updates.
Training took 5 min 20 sec on one A10 and peaked at 4.36 GiB allocated.
Three training rollouts reached the cap. W&B verification found all 22
reported loss observations and all 22 chart rows. Total orchestration
time, including the full evaluation, was about 20 min 25 sec.

| Panel | Baseline SQL | Trained SQL | Change | Baseline format | Trained format | Baseline length | Trained length |
|---|---:|---:|---:|---:|---:|---:|---:|
| main | 1,869/3,061 | 1,904/3,061 | +1.14 pp | 3,031 | 3,032 | 2,824 | 2,836 |
| low | 967/1,343 | 970/1,343 | +0.22 pp | 1,338 | 1,337 | 1,244 | 1,260 |
| medium | 566/973 | 575/973 | +0.92 pp | 965 | 966 | 852 | 847 |
| high | 336/745 | 359/745 | +3.09 pp | 728 | 729 | 728 | 729 |
| zero | 324/576 | 335/576 | +1.91 pp | 572 | 575 | 572 | 575 |

[Screen measurements](forward-kl-screen.json) ·
[Modal screen and evaluation](https://modal.com/apps/ansh251/main/ap-xLbhy8hPd7HKh1hlf3vQZM) ·
[Screen run in W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sequential-behavioral-forgetting/runs/d9197321c07cbdb711b7ae82)

[Smoke measurements](forward-kl-smoke.json) ·
[Smoke run in W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sequential-behavioral-forgetting/runs/5892a3f4fdf5c8060b65b5c8)

### Training history

![Forward KL, learning rate, gradient norm and capped rollouts](training-250k.png)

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

The checkpoint gained 35 MySQL matches on the main panel, including
23 in the high-budget subset, and 11 more on the separate zero-budget
subset. Format stayed nearly unchanged and length adherence increased
by 12 on the main panel, though medium-budget length adherence fell by
five. The gain is consistent with the student learning from useful
teacher differences at some visited positions, even though the frozen
teacher rarely recovered from fixed wrong prefixes. This experiment
leaves open which positions or teacher changes contributed to the gain.
The first and final KL values were 0.0280 and 0.0219 on different
student rollouts. Both loss values describe their respective training batches.

## Limitations

The 250,000-token screen is shorter than the earlier 2M-token runs. It
uses one seed. The gain is relative to the starting checkpoint and
leaves open whether pruning contributed more than another form of
continued training. This experiment tests one pruning rule and one loss
direction. Fixture agreement is weaker than equivalence on all data.

## Next experiment

Repeat the screen across seeds before enlarging the token budget. For
the pruning comparison, match the initialization, prompt pool, rollout
settings, and token budget against a table-only teacher. This would test
whether removing columns contributes to the observed improvement.
