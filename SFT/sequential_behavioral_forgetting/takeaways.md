# Sequential behavioral forgetting

## Question

Does high-thinking-only adaptation reduce no/low-thinking SQL behavior?

## Prediction

No/low joint success may decline, with more unwanted thinking on zero prompts.

## Controlled settings

See [the frozen protocol](plan.md). Two stages, 8M input tokens each; reuse
A/B/C's optimizer settings and one matched validation panel throughout.

## Measured results

Launched on December 13, 2026, with label `20261213-no-low-to-high-01`.
Stage 1 completed 244 updates and saved 8,000,028 input tokens. The final
update's training loss was 0.1185. vLLM passed native-model parity and saved
all 2,328 validation completions. The Stage 1 SQL baseline is:

| Requested thinking | Questions | Execution accuracy | Budget adherence | Joint success |
|---|---:|---:|---:|---:|
| Zero | 576 | 59.55% | 99.65% | 59.55% |
| Low | 576 | 58.85% | 92.71% | 55.03% |
| High | 576 | 58.51% | 99.65% | 58.51% |

High format adherence was 0% before high-thinking training: the ceiling-only
adherence metric does not require echoing the correct budget marker. Keep
format adherence visible when interpreting the otherwise similar high score.
Explicit-abstention detection on the held-out synthetic anchors was 89.67%
for zero and 100% for low; this remains a lexical proxy, not semantic review.

Both stages and all four evaluation passes completed. Stage 2 saved 8,000,310
input tokens at update 244; its last update's training loss was 0.12342.
The same 576 SQL questions per thinking instruction were evaluated throughout.

| Metric | Stage 1 | Stage 2: 2M tokens | Stage 2: 4M tokens | Stage 2: 8M tokens |
|---|---:|---:|---:|---:|
| Zero SQL execution accuracy | 59.55% | 47.74% | 50.17% | 51.74% |
| Low SQL execution accuracy | 58.85% | 47.57% | 50.00% | 53.13% |
| High SQL execution accuracy | 58.51% | 47.74% | 50.52% | 53.30% |
| Zero thinking-budget adherence | 99.65% | 0.00% | 0.00% | 0.00% |
| Low thinking-budget adherence | 92.71% | 0.52% | 0.00% | 0.00% |
| Zero joint success | 59.55% | 0.00% | 0.00% | 0.00% |
| Low joint success | 55.03% | 0.17% | 0.00% | 0.00% |

At completion, zero SQL accuracy lost **7.8125 percentage points** and low SQL
accuracy lost **5.7292 points**. Among initially correct zero answers, 100 of
343 became wrong (29.15%); 55 initially wrong answers became correct. For
low, 87 of 339 became wrong (25.66%); 54 initially wrong became correct.
These paired transitions explain why the fraction of previously correct
answers lost exceeds the net accuracy drop.

Every zero SQL prompt now elicited a thinking block. Median reasoning length
changed from 0 to 91 tokens for zero requests and from 43 to 91 for low
requests, exceeding the low SQL ceiling of 55. High format adherence rose
from 0% to 99.48%, while zero and low format adherence both fell to 0%.
Final explicit-abstention detection was 0% for both zero and low; this is
consistent with lost abstention behavior after removing that training source.

Downloadable result summaries, including source volume/path provenance:
[Stage 1](results/stage1.json), [2M](results/stage2_2m.json),
[4M](results/stage2_4m.json), [8M](results/stage2_8m.json).
The frozen panel SHA-256 is
`a9a6789b413f7c8d19fa1943d34fc1e3adc0e8416b2ea2de10b589629ef86614`.
Each evaluation scored 2,328 prompts: 1,728 SQL and 600 abstention.

- [Modal pipeline](https://modal.com/apps/ansh251/main/ap-ZkO72GixhZNd1wqW3QflA3)
- [Stage 1 W&B history](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sequential-behavioral-forgetting/runs/c3fdf46e5f14cae0c69d2e2a)

The user reported that the W&B trial expired. Subsequent work defaults to
offline tracking on the same Modal volume, retaining JSON/JSONL metrics without
requiring hosted W&B. The first inference attempt failed during the vLLM GPU
parity check. Resume uses the completed Stage 1 checkpoint, a bounded KV cache,
and a replacement pipeline. A malformed generated SQL expression exposed a
parser recursion failure; invalid predictions now count as failures rather
than aborting the panel (covered by a regression test). No completed training
or generation was repeated for that scoring fix.

The [current Modal pipeline](https://modal.com/apps/ansh251/main/ap-Wc0naGCH1bCpb2Zbk1NnSZ)
completed Stage 1 scoring and all Stage 2 training/evaluation with offline
logging. Final weights are on `sqlgen-sft-data` at
`sft/runs/sequential-forgetting-20261213-no-low-to-high-01-stage2_high_thinking/latest.pt`.
Evaluation source on `sqlgen-sft-data`:
`sft/evaluations/sequential-forgetting-20261213-no-low-to-high-01-stage1_no_and_low_thinking-tokens-8000000/results.json`.

## Explanation

The prediction was supported: high-only training overwrote the no/low response
behavior in this run, and also reduced SQL result accuracy. SQL accuracy
partially recovered between 2M and 8M, while no/low adherence stayed near zero.
Thus improving the new-stage training loss did not restore the older behavior.
The near-identical final reasoning lengths across requests, together with
correct high-budget formatting and incorrect zero/low formatting, support a
shift toward a common high-thinking response style.

This establishes a substantial observed forgetting baseline, not an isolated
causal estimate for reasoning length. The stages also differ in SQL question
distribution and abstention exposure. In particular, high-request execution
accuracy fell too, so Stage 2's gain was in high-format behavior rather than
a measured improvement in execution accuracy on this validation panel.

## Limitations

Single seed, single-fixture SQL comparison and lexical abstention detection.
Training difficulty/domain and abstention exposure also change at the switch.

## Next experiment

Compare high-only adaptation with replay starting from the same completed
Stage 1 checkpoint, preserving the panel, token budget and optimizer settings.
Measure both no/low retention and high-format acquisition. Any replay changes
SQL/abstention token exposure, so log actual source tokens alongside examples.
No mitigation run was launched as part of this baseline experiment. The
subsequent [mitigation study](../catastrophic_forgetting_mitigation/results/20261213-mitigation-v2/Takeaways.md)
is now complete and reported separately; its additional training must not be
counted as part of the two stages above.
