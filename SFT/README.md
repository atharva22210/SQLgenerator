# Supervised fine-tuning experiments

Start with the experiment's README/plan, then read its measured takeaways.
Checkpoints, full training datasets and offline W&B binaries stay on Modal;
the repository contains code, tests, reports and compact metric exports.

| Experiment | Code and protocol | Results |
|---|---|---|
| Qwen-labelled SQL SFT | [SQL fine-tuning](sql_finetuning/qwen_sft/README.md) | Takeaways inside its `abc`, `full`, `zero_8m`, and other experiment folders |
| Sequential zero/low → high training | [Sequential forgetting plan](sequential_behavioral_forgetting/plan.md) | [Baseline takeaways](sequential_behavioral_forgetting/takeaways.md) |
| Replay, LoRA variants, blends and soup | [Mitigation README](catastrophic_forgetting_mitigation/README.md) | [Measured comparison](catastrophic_forgetting_mitigation/results/20261213-mitigation-v2/Takeaways.md), with per-arm reports in the adjacent `records/` folder |
| Off/on-policy KD and self-distillation | [Distillation plan](distillation/README.md) | Plan only; no distillation runs are claimed here |

[Offline metric access](catastrophic_forgetting_mitigation/results/20261213-mitigation-v2/offline_logs/README.md)
explains the training JSONL/CSV files and evaluation W&B bundles. Local exports
are snapshots rather than live monitoring. Interim narratives may cover fewer
arms than the generated comparison; use each report's measured scope.

The SQL teacher preparation code remains at
[`pretraining_experiments/qwen_sql_teacher`](../pretraining_experiments/qwen_sql_teacher/README.md)
to preserve the Python module paths used by existing scripts and tests.
