# Offline experiment logs

This is a downloaded snapshot, not a live dashboard. Eight training arms are
complete in this snapshot; LoRA+ contains the interrupted history through
7,653,332 input tokens. The resumed trainer trims history to its checkpoint's
update before continuing, so interrupted updates can be recomputed. Refresh
this snapshot after the queue completes before drawing a final training curve.

## Open locally in VS Code

- [Combined training metrics](all_training_metrics.csv): one row per logged
  update, with a `configuration` column to separate runs.
- Each configuration folder contains the exact `history.jsonl`, a readable
  `history.csv`, and its saved `config.json`.
- [Evaluation comparison](../comparison.csv) and
  [acquisition versus retention plot](../acquisition_retention.svg).
- [Evaluation takeaways](../Takeaways.md); detailed reports and examples are
  under `../records/<configuration>/`.
- [Remote offline-bundle index](index.json) lists the exact W&B file paths
  found on the Modal volume when this snapshot was downloaded.

Use `non_padding_tokens` as the x-axis for training curves. Available columns
include `train/loss`, `train/lr`, `train/grad_norm` (before clipping),
`train/clipped`, `val/loss`, `perf/input_tokens_per_second`, peak GPU memory,
and cumulative high/old/pretraining source tokens. Validation loss is recorded
at checkpoint updates, so blank cells at other updates are expected. Its
teacher-forced loss is separate from generated MySQL execution accuracy.
Training loss is also affected by replay changing the target distribution.

## What was actually logged to W&B?

All nine mitigation training configurations use native JSONL logging. They
pass an empty W&B entity to the trainer, so **there are no W&B training run
bundles for these arms**. The training histories above are their full logged
metric records. Evaluation uses W&B in offline mode and writes binary run
bundles alongside the ordinary `results.json` and `scored.json`.

The remote files belong to workspace `ansh251`, environment `main`, volume
`sqlgen-sft-data`:

```text
/sft/runs/mitigation-20261213-mitigation-v2-<configuration>/history.jsonl
/sft/evaluations/mitigation-20261213-mitigation-v2-<configuration>-tokens-8000000/results.json
/sft/evaluations/mitigation-20261213-mitigation-v2-<configuration>-tokens-8000000/scored.json
/sft/evaluations/mitigation-20261213-mitigation-v2-<configuration>-tokens-8000000/wandb/offline-run-*/run-*.wandb
```

These volume-relative paths are mounted under `/vol` inside Modal containers.
They can also be inspected through Modal's volume browser. There is no hosted
W&B graph link while the runs remain offline. The local CSVs and SVG above
can be opened without a W&B subscription or upload.

An exact recorded evaluation bundle can be downloaded without syncing:

```sh
modal volume get --profile ansh251 --env main sqlgen-sft-data \
  /sft/evaluations/mitigation-20261213-mitigation-v2-replay_15_pretrain_5-tokens-8000000/wandb/offline-run-20261213_152915-bdbb6b09df78bc5473e05d99/run-bdbb6b09df78bc5473e05d99.wandb \
  /private/tmp/replay-pretrain-evaluation.wandb
```

Cloud sync would be a separate upload action; no sync was performed here.
