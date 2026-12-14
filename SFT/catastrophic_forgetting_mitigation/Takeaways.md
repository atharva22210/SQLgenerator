# Catastrophic forgetting mitigation and mechanisms

## Question

What changes during high-only adaptation, and which intervention preserves old
behavior while acquiring the new response format?

## Prediction

Replay may retain no/low instructions and abstention better. LoRA and weight
blends may trade acquisition for retention. These are unmeasured predictions.

## Controlled settings

See [the approved protocol](plan.md). Reuse the completed Stage 1 initializer,
same tokenizer/context, nine independent 8M-token training arms, five arithmetic
weight candidates and the frozen 2,328-prompt evaluation panel.

## Measured results

The matched-order sweep is running as `20261213-mitigation-v2`:
[Latest resumed Modal queue, December 14](https://modal.com/apps/ansh251/main/ap-3SeZI9adp4AflNsjIUhMsY).
**Interim analysis: all nine training arms are trained; eight are evaluated.**
The previous queue received cancellation signals during LoRA+ training; its
last logged progress was 7,653,332 input tokens. The available logs do not
establish the cancellation's cause. The resumed queue reuses saved checkpoints
and evaluation artifacts. LoRA+ has now reached 8,000,310 input tokens in 244
updates and its evaluation is running. LoRA+, five weight blends, and the four finalist
trajectory evaluations are not included in the conclusions below.
The partial v1 replay pilot is preserved and excluded from this comparison;
its reference diagnostics are reused after source-identity checks.
Eight arms have completed 8M-token training and main evaluation:

| Configuration | Zero SQL accuracy | Low SQL accuracy | High SQL accuracy | Zero adherence | Low adherence |
|---|---:|---:|---:|---:|---:|
| Naive high-only | 51.74% | 53.13% | 53.30% | 0.00% | 0.00% |
| 15% old-task replay | 56.60% | 54.69% | 56.94% | 99.65% | 70.83% |
| 15% old-task + 5% pretraining replay | 59.72% | 57.29% | 56.25% | 98.96% | 72.22% |
| Q/V LoRA, rank 16, LR 3e-4 | 58.16% | 48.96% | 49.83% | 99.13% | 4.69% |
| All-linear LoRA, rank 16, LR 5e-5 | 55.90% | 55.21% | 54.69% | 98.61% | 10.94% |
| All-linear LoRA, rank 16, LR 3e-4 | 58.16% | 52.26% | 52.60% | 98.96% | 0.69% |
| All-linear LoRA, rank 16, LR 1e-3 | 59.38% | 56.77% | 57.47% | 99.31% | 0.17% |
| All-linear LoRA, rank 64 | 58.16% | 53.65% | 55.21% | 98.96% | 1.39% |
| All-linear rsLoRA, rank 64 | 57.47% | 57.12% | 57.47% | 99.65% | 0.17% |

Each SQL cell has 576 matched held-out questions. Accuracy compares generated
SQL results on MySQL fixtures. Budget adherence alone does not require the
correct answer; **strict success requires correctness, length and format**.

| Configuration | Zero strict | Low strict | Mean zero/low strict | High strict |
|---|---:|---:|---:|---:|
| Stage 1 reference | 59.55% | 55.03% | 57.29% | 0.00% |
| Naive high-only | 0.00% | 0.00% | 0.00% | 53.30% |
| 15% old-task replay | 56.60% | 41.84% | 49.22% | 56.94% |
| 15% old-task + 5% pretraining replay | 59.72% | 44.79% | 52.26% | 56.25% |
| Q/V LoRA, rank 16 | 58.16% | 2.95% | 30.56% | 49.83% |
| All-linear LoRA, rank 16, LR 5e-5 | 55.90% | 8.68% | 32.29% | 54.69% |
| All-linear LoRA, rank 16, LR 3e-4 | 58.16% | 0.00% | 29.08% | 52.60% |
| All-linear LoRA, rank 16, LR 1e-3 | 59.38% | 0.00% | 29.69% | 57.47% |
| All-linear LoRA, rank 64 | 58.16% | 0.00% | 29.08% | 55.21% |
| All-linear rsLoRA, rank 64 | 57.47% | 0.00% | 28.73% | 57.47% |

Stage 1's high strict score is zero because its budget marker is wrong, despite
58.51% high-request SQL accuracy. This distinguishes acquisition of the high
response format from acquisition of SQL capability. A mean old-task score near
30% can hide almost complete loss of low behavior while zero behavior survives.

Replay therefore preserved substantial instruction-dependent behavior in this
seed while retaining high-request accuracy. Low adherence remains below the
Stage 1 baseline of 92.71%; neither replay recipe restores it completely.
The small difference between replay recipes is not a repeated-seed conclusion.

The queue stopped at the second replay arm's auxiliary SQL-opening check:
FP32 native and BF16 serving paths differed in one of four probe continuations.
A separately computed BF16 native reference exactly matched all vLLM probe
tokens. Reference precision is now recorded; inference settings and completed
MySQL scores remain unchanged. The second replay probe has now passed and
been scored. This precision check explains an earlier stop; it is separate
from the later cancellation during LoRA+. No inference dtype or scoring rule
was changed to obtain these results.

### Practical reading of the completed comparisons

- Replay plus pretraining currently has the highest mean zero/low strict
  success (52.26%), 5.03 percentage points below Stage 1. Pure replay retains
  49.22%, 8.07 points below Stage 1. Both substantially outperform naive
  high-only adaptation on retention while also improving its high strict score.
- Adding pretraining increases old strict success by 3.04 points relative to
  pure replay and decreases high strict success by 0.69 points. This is a
  promising tradeoff in this seed, not a demonstrated universal advantage.
- Every completed adapter retains approximately 99% zero-thinking adherence,
  but low-thinking medians grow to 81–89 tokens, above the 55-token ceiling.
  Replay keeps the low median at 46 (Stage 1: 43; naive: 91). Thus frozen
  backbones preserve direct answering much better than short reasoning here.
- Higher-LR all-linear adapters and both rank-64 methods also often choose the
  wrong marker for low requests: low format adherence is 0–0.69%. At LR 5e-5,
  low format adherence remains 95.49% but low length adherence is only 10.94%.
  These are distinct failure modes: a correct marker can accompany a long trace.
- Larger rank did not fix forgetting. At rank 64, rsLoRA raises high strict
  success from 55.21% to 57.47% relative to standard LoRA while old strict
  success moves from 29.08% to 28.73%. Its scale is eight times larger at fixed
  alpha and rank; the comparison changes effective update scale, not rank.
- Low-request abstention correctness/format proxy is 99.00–99.33% with replay.
  It is 98.67–99.67% for Q/V LoRA and all-linear LR 5e-5, but 19.33% at LR 3e-4,
  0% at LR 1e-3, 1% for standard rank 64 and 0% for rsLoRA. SQL accuracy alone
  would miss this old behavior loss. These are lexical/format proxies, not
  independently judged semantic refusal accuracy.

### Actual training work and logging

All completed arms made 244 updates. Measured update time sums input-token
count divided by the logged update throughput; it excludes checkpoint writes,
validation, startup, diagnostics and inference. It is **not total billed time**.

| Configuration | Measured update minutes | Updates clipped |
|---|---:|---:|
| 15% old-task replay | 8.47 | 1.23% |
| Replay + pretraining | 7.91 | 2.87% |
| Q/V LoRA, rank 16 | 7.40 | 0.00% |
| All-linear rank 16, LR 5e-5 | 10.63 | 0.00% |
| All-linear rank 16, LR 3e-4 | 11.16 | 0.00% |
| All-linear rank 16, LR 1e-3 | 10.87 | 0.00% |
| All-linear rank 64 | 9.91 | 0.00% |
| All-linear rsLoRA, rank 64 | 11.93 | 0.82% |

The best retention arms were not the ones with the fewest clipped updates;
gradient clipping frequency alone does not explain preservation. Source-token
logs verify 1,200,006 old tokens in both replay arms, plus 400,101 pretraining
tokens in the second arm. High-task exposure is 6.8M/6.4M versus 8M in adapters.

Open the [offline logging guide](results/20261213-mitigation-v2/offline_logs/README.md),
[combined training CSV](results/20261213-mitigation-v2/offline_logs/all_training_metrics.csv),
[generated comparison](results/20261213-mitigation-v2/Takeaways.md), and
[tradeoff plot](results/20261213-mitigation-v2/acquisition_retention.svg).
Training uses native JSONL; evaluation additionally has W&B offline bundles.
No W&B training bundles were created for these mitigation arms.

Mechanism diagnostics on the existing checkpoints
have completed, using a frozen 176-prompt subset (48 matched SQL triplets and
16 abstention pairs). On initially correct/adherent SQL cases:

| Fixed old target component | Stage 1 NLL/token | Naive Stage 2 NLL/token |
|---|---:|---:|
| Zero: format | 0.000081 | 1.304712 |
| Zero: SQL | 0.069029 | 0.198054 |
| Low: format | 0.000170 | 2.617054 |
| Low: reasoning | 0.100305 | 0.467452 |
| Low: SQL | 0.036407 | 0.094361 |

Mean budget-marker JS sensitivity across matched requests fell from 0.654631
to 0.000001963 nats. The marker preferences became almost invariant to the
requested budget. Relative embedding displacement was 0.283 and block
displacements were approximately 0.172–0.189 from Stage 1.

On the two fixed TRAIN examples per task, initial high-vs-zero gradient cosine
was +0.0187, high-vs-low -0.0151, and high-vs-abstention -0.0165. These local,
near-orthogonal values cannot by themselves explain the observed collapse.

Source: `sqlgen-sft-data:/sft/catastrophic_forgetting_mitigation/20261213-mitigation-v1/diagnostics/{stage1,naive_stage2}/results.json`.
[Completed diagnostic job](https://modal.com/apps/ansh251/main/ap-wlvyfmqDbrVQxBI1Bz1EvG).

The SQL-opening intervention on 48 fixed zero-thinking questions measured:

| Checkpoint | Free SQL accuracy | Supplied SQL-only opening |
|---|---:|---:|
| Stage 1 | 27/48 (56.25%) | 27/48 (56.25%) |
| Naive Stage 2 | 27/48 (56.25%) | 28/48 (58.33%) |

Only one answer changed in net correctness after scaffolding the naive model.
This small subset had equal free accuracy before/after adaptation, unlike the
full panel. It does not establish that supplying a format prefix repairs the
full-panel SQL decline. Preserve this limited result alongside the strong
budget-marker sensitivity change.

Validation: 302 repository tests completed successfully, with one CUDA-only
test skipped locally. Adapter merge/resume, source-token balancing, baseline
example order across epochs and safe legacy-resume rejection are covered.

## Explanation

The much larger format-loss rise and near-zero marker sensitivity provide
stronger evidence of response-policy drift than length adherence alone.
Conditional probability of old SQL also fell, but that is not proof of erased
SQL knowledge: imitation NLL can change for equivalent queries, and these
losses supply old reasoning/format context. The SQL-prefix intervention gave
only a one-answer net improvement on its 48 questions. This supports a small
scaffolding effect there, not a complete explanation of the full-panel SQL change.

Weight drift describes change, not causal responsibility. The gradient probe
does not support an explanation that all old/new gradients strongly oppose
each other. Replay, adapter and blend outcomes will provide further evidence.

Replay is the strongest intervention so far: it supplies an explicit old-task
training signal and preserves short reasoning and abstention much better.
Adapters still change the network function even when their backbone is frozen.
The strongest adapter results show selective drift from low to high reasoning,
rather than the naive model's complete loss of budget-marker sensitivity.
For example, mean marker JS is 1.0896 nats for rank-16 LR 5e-5 and 1.0986 with
replay, versus approximately zero for naive adaptation. Yet the former has only
10.94% low length adherence. Marker sensitivity alone therefore cannot certify
thinking-length control. The higher-LR adapters' JS near 0.63–0.68 can also hide
loss of the low/high distinction while preserving zero. Pair these probes with
the actual three-way response outcomes.

## Limitations

Single seed and reused validation; one fixture per SQL question; lexical
abstention proxy. Local gradient probes use only two examples per task and
do not model Muon's transformed momentum update. Teacher-forced targets are
fixed Stage 1 outputs with correctness flags, not independent gold reasoning.

## Next experiment

Execute the approved mitigation arms sequentially, saving actual source input
and supervised tokens, paired failures and mechanism measurements. Generated
per-arm reports and the comparison figure will appear under results/<label>/.
Finish LoRA+, evaluate all five blends, and examine the best replay/adapter at
2M and 4M. Those trajectories can reveal whether low behavior drifts early or
late; those measurements are still pending and are not inferred here.
