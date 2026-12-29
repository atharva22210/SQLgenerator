# Part B · Profiling a complete SQL training update

Can one A10 generate SQL, check it against MySQL and train the model fast enough to justify a larger experiment? The final ten-update run finished on one GPU. After the first update, generation averaged 28.79 seconds and the complete loop averaged 34.65 seconds including logging and periodic saves. This is the baseline for future comparisons.

## Read the experiments in order

| Experiment | What ran | What we learned |
|---|---|---|
| [1D · Reward throughput](exp_1d_reward_throughput/README.md) | Four CPU workers replayed 512 saved answers | [Scoring took 2.54 seconds](exp_1d_reward_throughput/Takeaways.md) with 128 answers per call. We tried sending smaller chunks during generation. |
| [1E.2 · GRPO correctness](exp_1e2_grpo_correctness/README.md) | A trainer used one saved batch for one optimizer step | [Sampler scores agreed closely](exp_1e2_grpo_correctness/Takeaways.md) and the model and optimizer reloaded exactly. |
| [1E.3 · Trainer efficiency](exp_1e3_trainer_efficiency/README.md) | Each setup replayed the same answers with a fresh optimizer | [Grouping similar lengths](exp_1e3_trainer_efficiency/Takeaways.md) reduced padding. The best replay took 4.12 seconds with 32 answers at a time. |
| [1F · Colocated RL](exp_1f_colocated_rl/README.md) | vLLM and the learner shared one A10 across ten successive updates | [Live measurements](exp_1f_colocated_rl/Takeaways.md) showed that 32 ran out of memory. With 16, the loop completed and the warm verifier wait averaged 0.18 seconds. |

## Follow one update

1. Start from SFT-1, the supervised SQL checkpoint. Keep one frozen copy as a reference. The sampler generates eight answers to each of 64 questions using the current policy.
2. As answers finish, send groups of 32 to the CPU verifier. It runs each candidate against the question's database and compares the output with a cached reference result. A known invalid answer earns zero. If a score remains unavailable after retry, withhold its whole question so the unknown result cannot change the other seven answers' relative credit.
3. Group Relative Policy Optimization (GRPO) compares the eight rewards within each question. For example, a successful answer in a mixed group receives positive advantage. A group with identical rewards has no relative reward signal. Each answer's loss is averaged over its own generated tokens.
4. Sort the scored answers by total sequence length, keeping each answer's advantage attached. This reduces the padding needed for the trainer. Up to 32 microbatches of 16 answers contribute to **one** optimizer update.
5. Refresh vLLM with the new weights and clear cached prefixes. The next update uses newly generated answers. A checkpoint at step 5 tested whether a fresh policy and optimizer could continue the same run.

## What to compare

The [Part A baseline](../part_a_inference/1b_vllm_tuning/9_matched_baseline.md) timed generation after warm-up. The [matched interface test](exp_1f_colocated_rl/Interface.md) explains why subtracting that number from a different batch cannot isolate streaming overhead. The [length study](exp_1f_colocated_rl/Lengths.md) explains the new generation limits. The [verifier review](exp_1f_colocated_rl/Verifier.md) distinguishes a wrong answer from a failed check.

The loop sampled 640 distinct training questions. It did not cover every question or measure generalization. Before comparing learning rates or KL penalties, fix a held-out validation set, use identical training assignments across candidates and compare execution accuracy, thinking-budget adherence and policy movement. No hyperparameter winner has been selected.

## Reproduce or inspect the results

Use the repository root and Python 3.13 with the locked dashboard dependencies. Install with `uv sync --locked --group dashboard`. Local report commands consume saved measurements. Modal commands launch paid jobs and require access to the main environment and the existing sqlgen-sft-data volume. Each README gives the relevant commands.

The takeaway files contain the results and links to the original runs. Links under `artifacts/` open only in a workspace containing those local outputs. Git excludes generated dashboards, raw responses, event logs and checkpoints. The HTML file beside the 1E.2 renderer is its source template.
