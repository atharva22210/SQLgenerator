# Experiment 0 · Can the trainer reproduce the sampler?

Hold SFT-1 fixed. Sample once, then score the same prefixes in native PyTorch and Hugging Face (HF). We expect exact weight mapping and alignment, with small BF16 probability differences. No optimizer, SQL reward or separate greedy generation.

From the repository root with the locked Python 3.13 environment and Modal main profile, run

```sh
.venv/bin/modal run -m RL.vllm_rollout_correctness.run
```

Use the [business training pool](../external_source_profile/business_pool/takeaways.md), 16 distinct questions drawn with seed 42, four per budget in zero/low/medium/high order. Sample four answers each at temperature 1 without filtering. Stop at EOS 0 or the smaller of 1,536 tokens and remaining context. Budget tags condition the model, they do not forcibly truncate reasoning.

1. Check the [export](../../SFT/sql_finetuning/qwen_sft/export.py) against the pinned native checkpoint before generation. Undo the Q/K coordinate permutation and check the scaled readout.
2. Compare next-token predictions on every generated prefix. Top-5 overlap is intersection size divided by five. Only native and HF expose full logits here. KL is native to HF in nats. Greedy agreement means equal argmax on shared prefixes.
3. Shift targets once, exclude prompt and padding, retain generated EOS. Check token identity and alignment against saved IDs.
4. Exponentiate native minus sampler log probability per token. Inspect the histogram and tails before using sampler scores for RL.

Require exact structural checks. Flag mean absolute log-probability error above 0.01, p99 above 0.05, mean ratio outside 0.995–1.005 or any ratio outside 0.8–1.2 for investigation. These are diagnostic targets, not statistical guarantees.

## Replaying the evidence

Install the dashboard group with `uv sync --locked --group dashboard`. The local Plotly report uses the [dashboard](../local_training_dashboards/dashboard.py) environment. Its input is a vector of token ratios, so it needs no training-update history or TensorBoard server.

The CPU audit and scoring use the locked training image. The [sampler image](../../SFT/sequential_behavioral_forgetting/inference.py) uses Python 3.12, vLLM 0.11.0 and Transformers 4.56.2. Both GPU stages request one A10 sequentially, each limited to 600 seconds. The frozen panel, model, ranked candidates and chosen log probabilities live under `/vol/rl_experiments/vllm-rollout-correctness-v1` on `sqlgen-sft-data`. A repeat reuses saved rollouts and reruns scoring. Use a new OUT directory for a fresh sample.

Local outputs are `artifacts/vllm_rollout_correctness/summary.json` and `ratios.html`. The ratio SD describes this population of tokens. Tokens within a response are correlated. The four budgets use different questions, so this is not a budget comparison.

## Why the log says Qwen3ForCausalLM

All three paths use our custom 50M SFT-1 checkpoint. The native path runs our [Transformer](../../model/transformer_35m.py). The [exporter](../../SFT/sql_finetuning/qwen_sft/export.py) selects the Qwen3 implementation because it supports our per-head query and key normalization. It writes our dimensions and remapped weights to a local directory. HF and vLLM load that directory offline. No pretrained Qwen weights or Qwen tokenizer enter the experiment. All three consume the same archived prompt IDs.

The successful A10 run used 4,096 KV blocks of 16 tokens and a 4,096-token scheduler limit, matching the [earlier baseline](../baseline_goldilocks/generation.py). An earlier attempt with automatic cache sizing hit a GPU memory access fault. The retry also changed GPU allocation, so the cause is unresolved. See [settings](../external_source_profile/settings.py) for the checkpoint SHA and the private audit.json for the pool digest.
