# Catastrophic forgetting mitigation and mechanism analysis

This experiment continues the completed no/low → high baseline. It tests nine
training configurations and five dense-weight blends, using the same Stage 1
initializer and frozen MySQL validation panel. No hosted W&B account is needed.

Read [plan.md](plan.md) for the controlled protocol and [Takeaways.md](Takeaways.md)
for current measured findings. Each completed arm gets its own Takeaways.md,
summary JSON, fixed before/after examples and diagnostic references.

## Code map

| File | Responsibility |
|---|---|
| config.py | Nine approved configurations and immutable baseline locations |
| adapters.py | Native LoRA/rsLoRA/LoRA+, dense export and factor-only resume |
| sampling.py | Whole-example replay with measured input-token shares |
| pretraining_replay.py | Explicitly authorized original TRAIN-only sample extraction |
| probes.py | Frozen matched questions and training-only gradient probes |
| diagnostics.py | Component NLL, budget-marker sensitivity, layer drift, gradient cosine |
| merging.py | Architecture-checked dense interpolation and soups |
| status.py | CPU cache, source identity and checkpoint checks |
| report.py | Per-arm analysis, examples, CSV and standalone Pareto figures |
| run.py | One durable coordinator executing GPU jobs sequentially |

The optimizer-update loop remains in
[the shared SFT trainer](../sql_finetuning/qwen_sft/train.py). Its assistant-only
masking, supervised-token-weighted accumulation, bf16 and chunked output loss
are reused. Pretraining examples explicitly supervise their ordinary token
continuations; they are not disguised as assistant conversations.

## Reproduce and collect

Use the repository's locked local Python 3.13 environment and Modal 1.6.3.
Training uses the locked image (Torch 2.10.0). vLLM inference uses its separate
Python 3.12 image with vLLM 0.11.0 and Transformers 4.56.2. CPU reporting adds
Matplotlib 3.10.7. No virtual environment or credentials belong in commits.

```sh
uv run --locked modal run --detach --profile ansh251 --env main \
  -m SFT.catastrophic_forgetting_mitigation.run::run \
  --label 20261213-mitigation-v2 --reference-label 20261213-mitigation-v1
```

The local entrypoint submits one durable remote coordinator. The coordinator
owns the remaining queue even if the client disconnects. It writes results to
`sqlgen-sft-data:/sft/catastrophic_forgetting_mitigation/<label>/`.
On normal completion the local entrypoint collects small reports into
`results/<label>/` here. Raw completions stay under `/sft/evaluations/` and
training checkpoints under `/sft/runs/mitigation-<label>-<configuration>/`.
Each training arm also saves immutable native snapshots at 2M, 4M and 8M tokens.

The v1 partial replay pilot is preserved and excluded from the final comparison.
The v2 sampler matches the existing naive high-SQL order across epoch reshuffles.
Its reference diagnostics are reused only after checking matching initializer
and data identities; no mitigation weights are inherited from the pilot.

The pretraining sample was transferred with explicit user authorization from
sanika-05 to ansh251: 1,000,038 TRAIN input tokens, 1,246 bounded examples,
same tokenizer fingerprint. Its SHA-256 is
`87e1dbdcbe24fc095ba14482a94a5d65b4dc56f2e0d5e3f39f1858c2e88629ed`.
Token payloads remain on Modal; source provenance is saved alongside the pool.
