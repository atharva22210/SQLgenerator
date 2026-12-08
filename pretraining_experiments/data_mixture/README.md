# SQL document mixture after Muon QK/decay selection

Test whether reducing the probability of choosing a SQL training document
improves English validation loss while preserving SQL performance. The user
specified **document-choice probabilities**, not input-token quotas. Keep the
existing sampler: each document draw chooses SQL with probability `sql_fraction`
and English otherwise. Longer SQL documents can make SQL's realized token share
larger than its document probability. At 50%, document choices are equally likely.

## Three-run plan

| Run | SQL document probability | English document probability | Training input tokens |
| --- | ---: | ---: | ---: |
| `sql-doc-25` | 25% | 75% | 32,768,000 |
| `sql-doc-40` | 40% | 60% | 32,768,000 |
| `sql-doc-50` | 50% | 50% | 32,768,000 |

Run all three from fresh seed-1 initialization. The 50% case is the within-suite
reference. Do not continue training from the winner's checkpoint: doing so would
include its previous 32.768M tokens and change the question. Draw documents with
replacement; these probabilities do not remove or permanently partition data.
The training examples differ across mixtures, although initialization, seed,
dataset build, evaluation samples, and total input-token budget are held fixed.

**Prediction, unmeasured:** lowering SQL probability should improve English loss
through more English exposure; SQL loss may worsen. The 40% case may offer a
useful compromise. Train loss alone is not a fair ranking because its mixture
changes. Ask both teammates to predict the SQL/English tradeoff before running.

## Exact controls

The [previous results](../muon_qk_decay_ema/takeaways.md) selected QK normalization
on and decay 0.1: final raw SQL loss **0.75436**, English **4.71652**; EMA SQL
**0.75878**. These are single-seed historical measurements. The launcher verifies
the saved winner settings and pins its dataset identity before starting a worker.
If either differs, stop and inspect rather than silently adopting a new baseline.

| Setting | Value |
| --- | --- |
| Model | Existing decoder: 6 layers, width 512, FFN 1408, 8 query / 4 KV heads, head width 64 |
| Tokenizer | Same saved BPE tokenizer; vocabulary read from pinned dataset/tokenizer, actual parameter count logged |
| Context / packing | 4,096 tokens; masked document packing, reset positions and isolated attention |
| Initialization | Fresh normal std 0.02; seed 1; tied embedding/output weights |
| QK normalization | On |
| Optimizer | Muon hidden matrices; companion AdamW embeddings/norms |
| Optimizer internals | Torch Muon defaults: momentum 0.95, Nesterov on, 5 Newton–Schulz steps, eps 1e-7; companion AdamW betas (0.9, 0.95), eps 1e-8 |
| Peak / final Muon LR | 0.01 / 0.001 |
| Peak / final companion LR | 0.0006 / 0.00006 |
| Weight decay | 0.1 for hidden matrices and embedding; zero on norm vectors |
| Gradient clipping | Global norm 1.0 |
| Microbatch / accumulation | 4 rows × 4,096 tokens × 2 microbatches = 32,768 input tokens/update |
| Updates / schedule | 1,000; WSD linear: 100 warmup, 700 constant, 200 cooldown |
| Precision / memory | BF16 autocast, FP32 parameters; shared checkpointing and chunked loss, chunk size 128 |
| Validation | Every 200 updates; 128 standalone documents per corpus; validation seed 12345 |
| EMA | Evaluation-only, half-life 1,638,400 input tokens (50 updates); retained for continuity |
| Checkpoints | Updates 100, 200, 400, 600, 800, 1,000, plus latest resumable state |
| Execution | One Modal A10 at a time; 4 CPUs, 16 GiB host RAM per GPU worker |
| Tracking | W&B project `sqlgen-data-mixture`, suite ID groups all three runs |

Reusing the shared loop retains target-weighted gradient accumulation, checkpoint
RNG restoration, document-boundary masking, and memory optimizations. Valid loss
targets can differ with mixture/document lengths even with identical input-token
budgets; `data/predicted_tokens` records that difference. No attention probe runs
in this comparison; the previous study's per-head diagnostic overhead is omitted.

## Resources and execution

Suite `sweep-e8543a457099` completed all three runs. See the
[measured takeaways](takeaways.md), [validation observations](validation_results.csv),
and [settings/results snapshot](measured_results.json). The commands below describe
how to submit a new suite; they are not needed to view the completed results.
Three full runs consume **98,304,000 input tokens**. As requested, launch goes
directly to the full runs without smoke checks.

Historical notes estimated about half an hour of A10 training per case, before
evaluation and I/O; use roughly 1.5 GPU-hours only as an unverified planning
estimate. Measured training-only timing is in the takeaways; end-to-end runtime
and dollar cost were not retrieved. The prior experiment's
$4 cap is not a newly authorized budget for this experiment. Before launch,
agree on the budget. Use the first full run's timing/provider billing to refine
the cost estimate. Each full run records memory and uploaded W&B histories.
Worker timeouts bound duration, not a dollar spend limit.

Use the existing locked `.venv` (`uv sync --locked` if needed). Local Python must
be 3.13; the shared remote image pins Python 3.13.15, uv 0.13.7, Torch 2.10.0,
Modal 1.6.3, and W&B 0.31.0, with remaining dependencies pinned in `uv.lock`.
Use provider interfaces for Modal authentication and the existing `wandb-secret`;
never paste credentials into chat or source files.

```sh
# Local configuration preview; does not submit training.
.venv/bin/python -m pretraining_experiments.data_mixture.plan

# Run only after agreeing on the experiment/resource budget.
.venv/bin/modal run --detach -m pretraining_experiments.data_mixture.launch --entity ENTITY --launch
```

Every worker's scalar histories, chart tables, and mixture telemetry are
verified through W&B before the next case starts. W&B uses the existing Modal
`wandb-secret`, project `sqlgen-data-mixture`, and a common suite group, with
`tokens_seen` as the scalar x-axis. Training loss, both learning rates, gradient
norm, raw/EMA SQL and English validation losses, token mixture, throughput, and
peak GPU memory are logged. Final comparison charts overlay all three runs.
Local offline SDK tests check chart construction; actual remote delivery is
verified after training, not claimed in advance. Full-run artifacts live in
`/vol/checkpoints/pretraining_experiments/data_mixture/<suite>/`: `plan.json`,
per-case `settings.json`, `metrics.jsonl`, `result.json`, checkpoints, and aggregate
`comparison.json` / `decision.json`. A failed case leaves earlier results intact;
the CLI starts a new suite, so do not blindly resubmit an interrupted full suite.

## Analysis after all three finish

Rank by final **raw SQL validation loss**, with 50% as the reference. Report
absolute SQL and English loss differences against that reference, both final
losses and update-800 losses, and any conflicting SQL/English tradeoff. EMA is
observational and does not change the ranking. Inspect token-weighted realized
SQL share, total SQL/English tokens, valid targets, gradient norms, throughput,
and peak memory alongside the loss curves. This is a next-token-loss experiment;
SQL execution accuracy is not measured.

The launcher writes measured summaries and overlays validation curves in W&B.
Downloaded `result.json` files can also be summarized locally:

```sh
.venv/bin/python -m pretraining_experiments.data_mixture.analysis path/to/sql25/result.json path/to/sql40/result.json path/to/sql50/result.json
```

Record observations and source links in [takeaways.md](takeaways.md). One seed
per setting gives no estimate of variance. If candidates are close, propose a
separate matched-seed repeat of the reference and contender; do not automatically
add runs or claim significance from this screen.
