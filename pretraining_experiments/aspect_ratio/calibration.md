# First milestone: three 6x512 runs at SQL40

Suite `calibration-839ddaf355d4` completed all three runs. See the
[measured findings](takeaways.md), [validation data](validation_results.csv), and
[diagnostic data](diagnostic_results.csv). Peak Muon LR 0.02 is the provisional
new-initialization winner; it did not beat the historical SQL40 recipe.

This implements only runs 1–3 of the [aspect-ratio plan](README.md). All use
40% probability of choosing a SQL document (English 60%); token shares are logged
as outcomes. They start from fresh identical seed-1 weights, not a trained model.

| Run | Muon peak / final LR | Weight decay | Companion AdamW peak / final LR |
| --- | --- | ---: | --- |
| 0.5x | 0.005 / 0.0005 | 0.1 | 0.0006 / 0.00006 |
| 1x | 0.01 / 0.001 | 0.1 | 0.0006 / 0.00006 |
| 2x | 0.02 / 0.002 | 0.1 | 0.0006 / 0.00006 |

The 6-layer, 512-wide model has FFN 1408, 8 query/4 KV heads with head dimension
64, tied embeddings, and 34,479,360 parameters (16,777,216 embedding/output;
17,702,144 other). QK normalization stays on. Decay applies to hidden matrices
and embeddings, with zero decay on normalization vectors. Keep the existing
Muon shape multiplier once; no new LR rescaling is applied.

## Initialization

Set `initialization='depth_scaled'`. Q/K/V and FFN gate/up matrices use normal
std `1/sqrt(fan_in)`. Attention output and FFN down matrices use
`1/sqrt(2 * n_layers * fan_in)`. Thus at 6x512 the stds are approximately
0.044194, 0.012758, and 0.007693 respectively; down has fan-in 1408.
Embeddings retain normal std 0.02 and norm scales retain their constructor values.
Input/output weights remain tied and are initialized once by the selected rule.
At width 512, the design's readout divisor `M=d/512` is 1; no readout scaling is
needed for this milestone. Width-dependent readout and other shapes are deferred.
This recipe is not an implementation of full muP.

The default remains `initialization='normal'`, preserving historical seeded
behavior. New checkpoints record the scheme in training and model configs;
legacy configs imply normal and cannot resume as depth_scaled.

## Why fixed decay rather than fixed LR times decay?

The question is which LR works best with the selected decay **0.1**. Decoupled
decay applies `W <- (1 - scheduled_lr * lambda) * W` before the optimizer's
gradient-based change. Fixed lambda therefore gives different cumulative
shrinkage at different Muon LRs. `plan.py` records the exact product of these
shrinkage factors across the schedule, ignoring gradient updates.

Holding Muon `LR * lambda` constant would require decay 0.2, 0.1, and 0.05,
respectively. That would be a different controlled experiment. Applying those
coefficients to companion AdamW would also change embedding shrinkage despite
its fixed LR, so the two parameter groups would need separate decisions. Here
both groups keep lambda 0.1 and the companion schedule is identical across runs.

## Execution and tracking

Use the existing locked Python 3.13 environment; the remote image pins Python
3.13.15, uv 0.13.7, Torch 2.10.0, Modal 1.6.3, and W&B 0.31.0. Dependencies remain
in the existing uv.lock. Modal authentication and the existing `wandb-secret`
supply credentials outside source/chat. The previous SQL40 settings and dataset
identity are read from `sqlgen-data:/checkpoints/pretraining_experiments/data_mixture/sweep-e8543a457099/sql-doc-40`.
Unexpected baseline controls or dataset identity changes stop the worker.

```sh
.venv/bin/python -m pretraining_experiments.aspect_ratio.plan
.venv/bin/modal run --detach -m pretraining_experiments.aspect_ratio.launch --entity dkbsingh7-iit-delhi --launch
```

Launch runs these cases sequentially on one A10, 4 CPUs, and 16 GiB host RAM,
with a 2-hour worker timeout per case. Timeout is not a dollar spending cap.
Each uses context 4096, microbatch 4, accumulation 2, 1,000 updates, and WSD
100 warmup / 700 hold / 200 linear cooldown. Total training budget: **98.304M
input tokens**. The previous same-shape mixture runs took about 28 minutes of
training-only time across three cases; startup, diagnostics, evaluation, IO,
and current provider billing add unmeasured overhead. No GPU smoke is required
for this calibration launcher, following the user's earlier skip-smoke direction.
Local correctness tests precede submission. No later shape runs are submitted.

W&B project: **sqlgen-aspect-ratio-calibration**, grouped by suite ID. The shared
loop logs raw/EMA losses, both LRs, gradients, mixture, throughput, and peak memory.
At initialization and every 25 updates, fixed SQL/English prefixes log per-layer
residual RMS. At those steps after initialization, selected expanding/contracting
matrices also log actual update/weight RMS including clipping and decay.
The pre-update copies briefly add memory and timing overhead; throughput includes
that capture but excludes the subsequent probe evaluation. Initial weight hashes,
empirical matrix stds, model configs, and exact parameter counts are saved.

Native scalar histories use `tokens_seen`; explicit training/validation charts
are uploaded when each run completes. After each case, a CPU coordinator verifies
uploaded histories/chart tables and diagnostic values, then publishes completed
comparison curves. Checkpoints retain updates 100, 200, 400, 600, 800, and 1,000
plus latest.pt. Artifacts live under
`/vol/checkpoints/pretraining_experiments/aspect_ratio/<suite>/`.

After three successful cases, `decision.json` selects the lowest final raw SQL
loss, alongside English/EMA losses, hold-end losses, throughput and peak memory.
`takeaways.md` and `validation_results.csv` are generated in the same suite folder.
The repository takeaway remains explicitly pending until those results are
imported. A new CLI launch creates a new suite: do not blindly resubmit after an
interruption; existing workers can resume only with their original suite ID.

## Before and after the experiment

Prediction: 0.01 should remain competitive, 0.005 may learn more slowly, and 0.02
may improve or be less stable under the new initialization. Ask the team to
predict before launching. Select by raw SQL loss, reporting the English tradeoff.
Use diagnostics to inspect the mechanism rather than assuming a gradient-norm
minimum is desirable. Report one seed as one seed; no statistical significance
or sample standard deviation is available. This milestone measures a joint
initialization/LR recipe, not proof of architecture or width transfer.
