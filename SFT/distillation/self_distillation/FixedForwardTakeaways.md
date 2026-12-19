# Fixed-dataset forward KL with the 50M student

## Question

Does the original 50M SFT checkpoint improve on held-out SQL questions
after learning from its own verified answers, scored by a frozen copy
with access to the training reference query?

## Prediction

Repeated ordinary sampling should add verified answers, and the fixed-data
KL run may improve execution while preserving format and budget adherence.
Generation coverage alone cannot establish a learning gain.

## Controlled settings

The original `qwen-filtered-high-token-share-8m-20261215-v1` 50M SFT model
generated every candidate. Each question had at most three ordinary
attempts, stopping as soon as one passed. The frozen dataset contains one
accepted row per source ID, with no hints in the student prompts. The
trainable model starts from the same SFT weights. A frozen copy sees
reference SQL and scores the same saved answer tokens. The student trains
with assistant-only forward KL. See the [run plan](FixedForwardKL.md).

Both checkpoints were scored on the same archived 3,061 low/medium/high
prompts and the separate 576 zero prompts, with greedy decoding and the
same MySQL scorer. The earlier historical result used a different judge
with an empty-result column check. The matched baseline below was scored
with the same judge as the trained checkpoint.

## Measured results

| Attempt | Answers generated | New verified answers |
|---|---:|---:|
| First | 22,528 | 9,865 |
| Second | 12,663 | 2,150 |
| Third | 10,513 | 1,035 |
| Total | 45,704 | 13,050 |

The frozen data contains 2,162,404 student input tokens. Accepted rows by
budget were 3,273 zero, 4,083 low, 3,098 medium, and 2,596 high. Of the
accepted rows, 3,501 matched an empty or all-NULL fixture result. The
student consumed 12,068 distinct examples and 2,000,097 input tokens in
122 updates. Training took 3 min 51 sec and peaked at 2.87 GiB allocated
GPU memory.

| Budget | Baseline SQL | Trained SQL | Baseline length → trained | Baseline format → trained |
|---|---:|---:|---:|---:|
| Low | 967/1,343 | 919/1,343 | 1,244 → 1,139 | 1,338 → 1,314 |
| Medium | 566/973 | 528/973 | 852 → 782 | 965 → 927 |
| High | 336/745 | 312/745 | 728 → 686 | 728 → 686 |
| Main panel | 1,869/3,061 | 1,759/3,061 | 2,824 → 2,607 | 3,031 → 2,927 |
| Zero, separate subset | 324/576 | 346/576 | 572 → 571 | 572 → 571 |

[Full data, training, and evaluation metrics](fixed-forward-full-comparison.json) ·
[Modal run](https://modal.com/apps/ansh251/main/ap-ogzcnXYVyqgC3dTbAbZKSU)

![Training loss on the matched verified answers](training-loss.png)

These are separate training objectives on the same examples. Each panel
shows 122 updates, with a trailing ten-update mean. Compare downstream
[execution accuracy](execution.png) to decide which target helped.

## Explanation

Main-panel SQL accuracy fell from 61.06% to 57.46%. The model lost 344
previously correct main-panel answers and gained 234. Zero improved from
56.25% to 60.07%, with 45 gains and 23 losses. Main-panel length adherence
fell from 92.26% to 85.17%. Truncated outputs increased from 30 to 104
on the main panel.

The fixed verified dataset did not translate into better execution across
the reasoning budgets under this forward-KL setup. The 16-example
[teacher-context check](teacher-context-check.json) showed that adding the
reference changed the teacher's probabilities and reduced its probability
on the exact sampled SQL. A different but equivalent query can still be
a valid target, so that check does not establish a cause of the regression.

### Where the regression occurred

The two scored journals have identical prompt IDs and order. On the
3,061-query panel, combined format and length passes fell from 2,824 to
2,607. Completed answers with valid tags but too much thinking rose from
207 to 320, and output-cap hits rose from 30 to 104. Another 30 trained
outputs ended without passing format. Repetition appeared in inspected
truncated outputs. Among the 2,499 prompts on which both checkpoints
passed format and length, correct queries still fell from 1,588 to 1,535.

A read-only CPU audit selected 36 baseline-correct, format- and
length-adherent held-out answers across low, medium, and high. It used
12 stable prompts, 12 adherence regressions, and 12 runnable SQL
regressions. The three conditions scored identical saved response
prefixes. On the 12 adherence regressions, mean probability on the
saved closing thinking tag was 98.99% with the original checkpoint,
95.55% with the reference-conditioned teacher, and 94.91% with the
trained student. All three retained approximately 100% EOS probability
after the saved complete answer. On the 12 runnable SQL regressions,
mean per-token negative log probability of the original correct SQL
was 0.040, 0.064, and 0.055, respectively. Lower is more favorable.

This is a diagnostic selected by observed outcome. It shows the direction
in which the teacher prompt and continued training shifted the measured
probabilities. It does not establish the population average or prove
that a particular probability shift caused the free-generation failure.
Another equivalent SQL answer can legitimately have different tokens.
The saved-prefix EOS check says little about whether a repetitive rollout
will reach a valid ending. References in this audit were used only after
training to diagnose the checkpoints.
[Audit data](fixed-forward-regression-audit.json) ·
[Modal audit](https://modal.com/apps/ansh251/main/ap-THPUcsMxcaW3ijPDVopPii)

## Limitations

This run changes the training answers and the loss at the same time. It
does not separate effects from selecting already successful student
outputs, the reference-conditioned teacher prompt, or the amount of
additional training. A result match on a single fixture can be weak,
especially for empty or all-NULL results. The verifier does not validate
each reasoning statement. Results cover one seed.

## Next experiment

The [matched cross-entropy run](FixedCrossEntropyTakeaways.md) started from the same SFT weights and solved 181 more questions than this KL run. Both runs used the same verified answers.
