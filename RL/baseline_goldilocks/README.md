# Original-SFT baseline and Goldilocks profiling

Question: how frequently does the original SFT model produce mixed binary
execution rewards within eight independent temperature-1 samples? Does the
existing easy/medium/hard sampling plan select useful relative-reward groups?

Prediction, unmeasured before the run: easier prompts will have more correct
samples, but structural difficulty may not predict model success. Mixed groups
provide a binary-reward policy-gradient signal; all-zero/all-one groups do not.

This evaluation reads the unchanged 8,000,025-token token-share SFT checkpoint,
the frozen RL dataset's stored zero-budget prompt IDs and its 55:30:15 sampling
manifest. It samples 256 training groups with replacement within difficulty
bins, rounding target bin counts to 141 easy / 77 medium / 38 hard. All eligible
validation prompts are evaluated once as eight-rollout groups. Eligibility is
the deployed verifier's capability manifest plus existing context guards. It
does not edit records, remove dataset examples or change sampling manifests.

Two independent A10 replicas use vLLM 0.11.0, BF16, continuous batching,
paged KV caching, automatic prefix caching, chunked prefill, 64 active sequences
and 65,536 KV token slots per GPU. The existing FlexAttention backend supports
the custom head size. Native FP32/BF16 and repeated cached-prefix greedy parity
checks precede sampling. Temperature=1, top_p=1, top_k=-1, n=8; EOS=0, cap=1,536
response tokens subject to the existing context limit. No beam search, rejection
sampling, deduplication or forced output diversity is used.

The shared deployed `sqlgen-rl1-mysql-verifier` receives batches, keeping train
and validation namespaces separate. Unavailable results are not zero rewards;
groups containing unavailable results are counted explicitly and omitted from
pass@k and histogram denominators. There is no reward shaping or model training.

pass@1 is mean sampled success, not a separate greedy run. pass@4 and pass@8
use `1 - C(8-c,k)/C(8,k)`. Report per-difficulty histograms, mixed-group fraction,
response/reasoning lengths, truncation, verifier timing and measured generation
throughput. Reasoning length includes an unclosed thinking block if present.
All-zero prompts should normally produce no reasoning.

Run:

```bash
python -m unittest tests.test_rl_goldilocks
modal run --detach --profile rl-exp --env main -m RL.baseline_goldilocks.run
```

All experiment artifacts are under
`sqlgen-sft-data:/rl_experiments/baseline-goldilocks-20261227-v1/`:
`preparation.json`, `eligibility.json`, `panel.json`, `model/` (inference export),
`parity.json`, `shard-*/{parity.json,batch-*.json,summary.json}`, `rollouts.jsonl`
and `metrics.json`. Partial shard batches are resumable. Source checkpoint and
dataset checksums are recorded. No optimizer, GRPO code or training is involved.

Resource expectation before measurement: two A10 GPUs with 4 CPUs/16 GiB host
RAM each, plus the existing shared 4-CPU/8-GiB MySQL container and a short CPU
export/report step. Setup and compilation can dominate this small-model run.
No speed or cost result is claimed until measured.

Prefix-cache implementation reference:
[vLLM 0.11.0 FlexAttention source](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/attention/backends/flex_attention.py).
