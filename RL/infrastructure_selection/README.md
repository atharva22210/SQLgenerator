# Choosing infrastructure for SQL RL

Optimize cost per complete cycle subject to elapsed time. For Part A target $3, review at $3 and stop before $5 including failed starts. Use [Modal rates](https://modal.com/pricing) and account for billed startup separately from measured generation.

1. **Part A · inference** — [1A finite baseline](part_a_inference/1a_baseline/README.md), 1B vLLM tuning, 1C A10/L4/L40S price comparison. Keep continuous batching, prefix caching, K=8 and sampling fixed. Give each comparison its own plots and takeaway.
2. **Part B · RL profiling** — measure complete updates, replay SQL checks, tune training and validate weight refresh and resume.
3. **Part B · GPU layouts** — compare colocation, synchronous separation and pipelining before considering stale-policy rollouts.

## Part A decision

Keep the original A10 baseline for RL profiling. Use eager BF16, 64 concurrent sequences, 4,096 scheduled tokens, 4,096 fixed KV blocks of 16 tokens, continuous batching, prefix caching, shuffled questions and top-five scores.

The [matched comparison](part_a_inference/1b_vllm_tuning/9_matched_baseline.md) measured 24.40 seconds per warm batch of 512 answers and 2,144 generated tokens/s overall. [L40S](part_a_inference/1c_gpu_comparison/Takeaways.md) was faster but cost more per answer, including at [128 sequences](part_a_inference/1c_gpu_comparison/128_sequences.md). L4 stayed queued and was dropped. These are inference measurements only.

The [1B](part_a_inference/1b_vllm_tuning/README.md) and [1C](part_a_inference/1c_gpu_comparison/README.md) instructions rebuild reports from local traces. Generated JSON and HTML under `artifacts/` are ignored by Git. The traces preserve response lengths and fingerprints, so reward replay requires a separate source of generated SQL.
