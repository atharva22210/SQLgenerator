# Choosing infrastructure for SQL RL

Optimize cost per complete cycle subject to elapsed time. For Part A target $3, review at $3 and stop before $5 including failed starts. Use [Modal rates](https://modal.com/pricing) and account for billed startup separately from measured generation.

1. **Part A · inference** — [1A finite baseline](part_a_inference/1a_baseline/README.md), 1B vLLM tuning, 1C A10/L4/L40S price comparison. Keep continuous batching, prefix caching, K=8 and sampling fixed. Give each comparison its own plots and takeaway.
2. **Part B · RL profiling** — measure complete updates, replay SQL checks, tune training and validate weight refresh and resume.
3. **[Part B · GPU layouts](part_b_gpu_layouts/README.md)** — compare one A10 with synchronous and asynchronous two-A10 training before selecting the layout for hyperparameter search.

## Part A decision

Keep the original A10 baseline for RL profiling. Use eager BF16, 64 concurrent sequences, 4,096 scheduled tokens, 4,096 fixed KV blocks of 16 tokens, continuous batching, prefix caching, shuffled questions and top-five scores.

The [matched comparison](part_a_inference/1b_vllm_tuning/9_matched_baseline.md) measured 24.40 seconds per warm batch of 512 answers and 2,144 generated tokens/s overall. [L40S](part_a_inference/1c_gpu_comparison/Takeaways.md) was faster but cost more per answer, including at [128 sequences](part_a_inference/1c_gpu_comparison/128_sequences.md). L4 stayed queued and was dropped. These are inference measurements only.

The [1B](part_a_inference/1b_vllm_tuning/README.md) and [1C](part_a_inference/1c_gpu_comparison/README.md) instructions rebuild reports from local traces. Generated JSON and HTML under `artifacts/` are ignored by Git. The traces preserve response lengths and fingerprints, so reward replay requires a separate source of generated SQL.

## Part B decision

[Read the profiling experiments in order](part_b_rl_profiling/README.md) or [go directly to the completed 1F run](part_b_rl_profiling/exp_1f_colocated_rl/Takeaways.md#completed-rerun-on-30-december-2026).

Retain one A10 as the measured baseline. Generate eight answers for each of 64 questions, verify in chunks of 32 on CPU and train on length-sorted microbatches of 16. After the first step, ten-step profiling measured 28.79 seconds of generation per update and 34.65 seconds overall including logging and periodic checkpoint work. The model and optimizer passed the step 5 recovery check.

The 59-minute estimate for four passes is a projection. The observed run covered only 640 training questions. The [two-GPU comparison](part_b_gpu_layouts/Takeaways.md) retained one A10 for the learning-rate and KL search. A fixed validation set is needed to compare learning quality.
