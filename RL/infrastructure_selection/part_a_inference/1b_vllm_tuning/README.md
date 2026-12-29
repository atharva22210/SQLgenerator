# 1B · Tuning a finite rollout batch on A10

[Open the local dashboard](../../../../artifacts/rl/1b/index.html) in a browser. Select an experiment tab. Run numbers start at one. The warm comparison excludes the first full batch. The scatter plot compares sampled GPU activity with generated tokens per second. The links below the charts open individual answer distributions, completion curves and hardware traces.

[Scores](1_scores.md) · [Graph mode](2_graphs.md) · [Concurrency](3_concurrency.md) · [Scheduled tokens](4_tokens.md) · [Cache sizing and memory decision](5_cache.md)

Use the [1A environment](../1a_baseline/README.md). A single invocation below launches one paid trial on Modal. Choose a name from [tuning.py](../tuning.py). Review remaining spend before each invocation. The second command rebuilds plots locally from saved JSON.

```sh
.venv/bin/modal run -m RL.infrastructure_selection.part_a_inference.baseline --setting scores
.venv/bin/python -m RL.infrastructure_selection.part_a_inference.compare
```

Each trial starts one engine. Clear the prefix cache between batches. Keep continuous batching and within-batch prefix caching on. Initialization and short warm-up are shared by all traces in the same trial directory. Count them once for cost. Each trace adds reset time, a sampled-token fingerprint per response and the requested score count to the 1A schema. Token fingerprints detect changed sequences without storing model output text.

For finalists, batch zero uses seed 42 and absorbs first-use work. Then compare the same questions and per-prompt sampling seeds in shuffled and descending thinking-budget order. Run shuffled first for seeds 142 and 342 and high-budget first for seed 242. Each panel has 64 questions × 8 answers. Changing the panel seed changes both question selection and sampling. Sample standard deviations describe variation across three panels, not statistical significance.

[Combined finalists](7_finalists.md) · [Request ordering](8_order.md)

Across 11 successful 1B engines, 34 complete batches produced 17,408 responses. At the planning rate of $0.00036292/s for an A10, four CPU cores and 16 GiB, 1,590.2 measured seconds cost about $0.58. This excludes container provisioning, validation, serialization and teardown. Several engines logged shutdown errors after returning the results. All saved completion and token totals reconciled. Actual account billing remains unverified.

[Matched baseline comparison](9_matched_baseline.md) supersedes the provisional recommendation. The original A10 baseline remains the reference.
