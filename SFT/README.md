# Supervised fine-tuning experiments

Start with the [SQL experiment guide](sql_finetuning/README.md). It explains
what each name means, the order of the work, and which comparisons use the
same data, inference engine and SQL judge. Each report separates the question,
prediction, settings, measured results, explanation, limitations and next step.
Checkpoints, full training datasets and offline W&B binaries stay on Modal;
the repository contains code, tests, reports and compact metric exports.

| Experiment | Code and protocol | Results |
|---|---|---|
| Earlier optimizer search and diagnostics | [Earlier SFT](sql_finetuning/initial_sft/README.md) | [Recovered optimizer comparison](sql_finetuning/initial_sft/search_takeaways.md) and individual diagnostic reports |
| Qwen-written SQL targets and SFT | [Qwen-data SFT](sql_finetuning/qwen_sft/README.md) | [Reasoning-only training](sql_finetuning/qwen_sft/full/takeaways.md), [zero-answer data](sql_finetuning/qwen_sft/zero_data/takeaways.md), [direct-answer SFT](sql_finetuning/qwen_sft/zero_8m/takeaways.md) |
| SQL, abstention and chat mixture | [A/B/C protocol and results](sql_finetuning/qwen_sft/abc/takeaways.md) | Single-seed SQL comparison; chat consumed about 48% of C's input tokens |
| Same-question thinking instructions | [Paired comparison](sql_finetuning/qwen_sft/paired/takeaways.md) | Low → high fixed 23 answers and broke 40 |
| High-target audit and filtering | [Audit](../pretraining_experiments/qwen_sql_teacher/high_budget_audit/takeaways.md) | [Token-share sampler](sql_finetuning/token_share/takeaways.md), [original sampler](sql_finetuning/filtered_original/takeaways.md) |
| Pretrained/SFT weight blend | [20/80 blend](sql_finetuning/pretrained_sft_soup/takeaways.md) | Aggregate SQL accuracy declined; no extra training |
| Sequential zero/low → high training | [Sequential forgetting plan](sequential_behavioral_forgetting/plan.md) | [Baseline takeaways](sequential_behavioral_forgetting/takeaways.md) |
| Replay, LoRA variants, blends and soup | [Mitigation README](catastrophic_forgetting_mitigation/README.md) | [Measured comparison](catastrophic_forgetting_mitigation/results/20261213-mitigation-v2/Takeaways.md), with per-arm reports in the adjacent `records/` folder |
| Off/on-policy KD and self-distillation | [Distillation plan](distillation/README.md) | Planning record here; D2 implementation/evaluation is tracked separately |

[Offline metric access](catastrophic_forgetting_mitigation/results/20261213-mitigation-v2/offline_logs/README.md)
explains the training JSONL/CSV files and evaluation W&B bundles. Local exports
are snapshots rather than live monitoring. Interim narratives may cover fewer
arms than the generated comparison; use each report's measured scope.

The SQL teacher preparation code remains at
[`pretraining_experiments/qwen_sql_teacher`](../pretraining_experiments/qwen_sql_teacher/README.md)
to preserve the Python module paths used by existing scripts and tests.
