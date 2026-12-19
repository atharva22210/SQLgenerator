# Rebuilding the distillation figures

The plots use saved measurements. From the repository root, with Python
3.13 and Matplotlib 3.10.8 installed, run the following commands. They
write PNG files beside the relevant experiment reports and need no Modal,
GPU or W&B connection.

```bash
python SFT/distillation/plot_comparisons.py
python SFT/distillation/on_policy_self_distillation/plot_training.py
```

## Which measurements are in each plot?

[Full Qwen series](qwen_off_policy_forward_kl/FullSeries.md) and
[fixed 50M comparison](self_distillation/README.md) each include an
execution chart and a training chart. The [comparison script](plot_comparisons.py)
checks that the update sequence and final token count match the run summary.

The five CSV files are scalar extracts from the archived Modal volume
`sqlgen-sft-data`. Each row is one optimizer update. The horizontal axis
counts cumulative student input tokens since the start of that stage.
The vertical axis shows loss averaged over answer tokens in the update.
A trailing mean gives equal weight to ten consecutive updates, starting
at update ten. Use the raw trace for the earliest updates. The files
also preserve the gradient norm before clipping.

- The [fixed Qwen](qwen_off_policy_forward_kl/qwen-common-teacher-off-policy-forward-2m-v1.csv),
  [fresh forward](qwen_off_policy_forward_kl/qwen-common-teacher-on-policy-forward-2m-v1.csv)
  and [fresh reverse](qwen_off_policy_forward_kl/qwen-common-teacher-on-policy-reverse-2m-v1.csv)
  files each have 242 rows. The original path is
  `sft/distillation/qwen_off_policy_forward_kl/<CSV stem>/train-summary.json`.
  The [full series JSON](qwen_off_policy_forward_kl/full-series-results.json)
  supplies the checkpoint scores.
- [50M forward KL](self_distillation/forward-kl.csv) and
  [50M cross-entropy](self_distillation/cross-entropy.csv) each have 122
  rows from `sft/runs/fixed-plain-three-draw-2m-v1-<CSV stem>/summary.json`.
  Both runs used the same verified examples. The evaluation sources are
  the [KL comparison](self_distillation/fixed-forward-full-comparison.json)
  and [CE comparison](self_distillation/fixed-cross-entropy-results.json).

The [on-policy 50M script](on_policy_self_distillation/plot_training.py)
uses the local hint, continuation, optimizer, paired-result and fixed-prefix
JSON records. Its training curves use five-update smoothing. Its diagnostic
figures include the short screen and restricted-pool run so the effect of
repeating questions can be examined separately from the main comparison.

## Reading the charts

Accuracy bars are greedy evaluation endpoints. They cannot locate the
best update within a run. The main score divides the total low, medium
and high matches by 3,061. Zero has its own denominator of 576. Training
curves show how well each model fit its objective. The loss scales differ
between panels, and a lower value across different objectives does not
rank the resulting models.
