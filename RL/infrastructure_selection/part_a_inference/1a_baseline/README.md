# 1A · How long does one finite rollout batch take?

Run from the repository root with the locked Python 3.13 environment and Modal main environment. The first command spends GPU time. The second runs locally on the JSON path printed by the first.

```sh
.venv/bin/modal run -m RL.infrastructure_selection.part_a_inference.baseline
.venv/bin/python -m RL.infrastructure_selection.part_a_inference.report artifacts/rl/1a/1798543865074892000.json
```

Use the [audited SFT-1 export](../../../vllm_rollout_correctness/Takeaways.md) and [business training pool](../../../external_source_profile/business_pool/takeaways.md). Remote Python 3.12, vLLM 0.11.0, Transformers 4.56.2. Seed 42 selects 13 Gretel and 3 Shop questions for each of four budgets without replacement. Warm up on four disjoint prompts capped at 64 tokens and reset the prefix cache. Submit all 64 prompts together. No SQL, reward or optimizer work.

The local JSON stores the prompt manifest, answer lengths and finish reasons. Each engine event contains elapsed seconds, new tokens, child completions, running and waiting counts. GPU samples contain elapsed seconds, utilization percent and used GiB. The HTML report sits beside the raw file under ignored artifacts. Recreate plots without launching Modal. The version-specific engine hook measures host receipt before grouping. The final partial second is omitted only from the tokens/s bars.
