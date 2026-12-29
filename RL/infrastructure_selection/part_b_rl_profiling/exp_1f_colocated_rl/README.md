# 1F · Ten synchronous updates on one A10

Can vLLM generate answers and the GRPO learner train on the same A10 without losing synchronization? We ran ten consecutive updates to measure the full loop, including CPU scoring, weight refresh and recovery. [Results and limitations](Takeaways.md) explain the early failures and final configuration.

## Reproduce

Run from the repository root with the existing Modal environment and SFT-1 volume. The first command allocates paid compute. The two local commands rebuild the timing and learning dashboards from the printed result path.

```sh
.venv/bin/modal run --detach -m RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.run
.venv/bin/python -m RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.report artifacts/rl/1f/RUN_ID/result.json
.venv/bin/python -m RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.learning artifacts/rl/1f/RUN_ID/result.json
```

Keep the local launcher open for the handoff from CPU preparation to GPU training and local download. Replace RUN_ID with the printed timestamp. Open index.html for timing and learning.html for policy diagnostics. The events directory contains the scalar series for TensorBoard. The remote volume sqlgen-sft-data stores history and checkpoints under rl_experiments/1f-colocated/RUN_ID.

Each update samples eight answers for 64 fresh questions, verifies completed answers in groups of 32 on CPU, then trains on fully scored groups. A reward group always belongs to one question. Sorting happens after assigning advantages. A training microbatch contains 16 answers and up to 32 backward passes contribute to one AdamW step. Entropy runs every step. Steps 5 and 10 include an extra forward pass to measure how far the policy moved.

After each step the sampler reloads the policy, checks fused BF16 weights and clears its prefix cache. At step 5 the process reloads a checkpoint into a new policy and optimizer and checks their tensors before continuing. The test keeps the sampler and verifier processes alive. It does not simulate losing a worker.

## Rerun after diagnosing the first attempt

[Length analysis](Lengths.md) · [Verifier behavior](Verifier.md) · [Interface timings](Interface.md)

The integrated rerun uses per-budget total caps of 256, 311, 335 and 768. A separate four-prompt warm-up is timed as part of GPU startup. A capped response with incomplete SQL earns zero. Only complete, verified tagged SQL can keep positive credit at the cap. The timing dashboard separates sampling from residual wait and logs all 512 sampled answers even if a group must be withheld.

The private volume holds events-STEP.json with affected answer IDs, SQL or diagnostic text, retry details and reasons. Do not publish these files. The local result contains aggregates only. Reference availability is checked before GPU allocation. Each input can trigger one database retry. A parser fallback replays a 32-answer chunk through the same guard. The retry counter measures answers retried, including these replays. A persistent unscored answer withholds all eight answers for that question from the update.

Upon automatic GPU restart the same run ID can restore step 5 if both the checkpoint and matching resume.json were published. Earlier interruptions restart from the original model. The worker restarts with a cold sampler. The in-process test does not establish reliability under real preemption.

## Reproduce the diagnostics

Run from the repository root. The first two commands use CPU. The third uses paid A10 time. The last command builds the paired charts offline using the timestamp printed by the benchmark.

```sh
.venv/bin/modal run -m RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.lengths
.venv/bin/modal run -m RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.audit
.venv/bin/modal run --detach -m RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.bench
.venv/bin/python -m RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.diagnostics artifacts/rl/1f/diagnostics/TIMESTAMP
```
