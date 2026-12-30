# 1G · Should generation and training share an A10?

The [1F profile](../part_b_rl_profiling/exp_1f_colocated_rl/Takeaways.md) completed ten SQL reinforcement learning updates on one A10. Generation took 28.79 seconds per warm update and training took 3.71 seconds. A second GPU could run those jobs at the same time, but we would pay for both devices while the slower one finishes.

**Decision.** Use one A10 for the learning-rate and KL search. Two A10s saved at most 1.48 seconds per warm update while raising estimated cost by at least 76%. The screen measured throughput and policy stability. Learning quality remains to be evaluated. [Evidence and results](Takeaways.md)

## What changes between layouts?

The sampler uses vLLM to write SQL. The learner uses PyTorch to update the policy. A separate CPU worker scores finished answers against MySQL in every layout.

| Layout | Where the models live | When generation of batch 2 starts | What the comparison tests |
|---|---|---|---|
| A · Colocated | One A10 holds both | After update 1 refreshes the sampler | Measured baseline from 1F |
| B · Synchronous | A10 for sampling, A10 for learning | After update 1 reaches the sampler GPU | Does separate memory compensate for transfer time and idle GPUs? |
| C · Asynchronous | Same two A10s as B | While the learner trains on batch 1 | How much time can overlap save, and does using older answers change learning? |

### Which model wrote each batch?

Call the starting weights version 0. Each optimizer update creates one new version. The table shows the version that generated the answers and the version the learner starts from.

| Update | A and B sampler | C sampler | Learner before update |
|---|---:|---:|---:|
| 1 | 0 | 0 | 0 |
| 2 | 1 | 0 | 1 |
| 3 | 2 | 1 | 2 |

In C, keep at most one batch ahead. Never change weights midway through generation. At each boundary, wait for the previous update and the new batch's rewards, then install the latest completed weights before launching the next batch. Use each answer once and preserve its original sampled token probabilities. A stale batch is different from training repeatedly on the same answers.

## How to run a fair comparison

1. **Check the handoff.** Send one short batch between two GPUs. Verify answer IDs, token counts and sampled probabilities. After an update, check every transferred policy tensor, clear the prefix cache and verify the next sampler version.
2. **Measure B before C.** Start each from SFT-1. Check that the synchronous learner agrees with the sampler as closely as in 1F. Then allow one version of lag in C and verify it never exceeds one. Stop on dropped or duplicated answers, mixed policy versions within a batch or nonfinite updates.
3. **Profile ten updates per layout.** Reuse the [1F question plan](../part_b_rl_profiling/exp_1f_colocated_rl/plan.py), seed 42, 64 questions × eight answers, four balanced thinking budgets and total caps of 256, 311, 335 and 768 tokens. Keep microbatches of 16 sorted by length, a peak learning rate of 1e-6, KL coefficient 0.01, and the same verifier and checkpoint cadence. Repeat A if the instrumentation or workload changes.
4. **Check learning quality in a later study.** The ten-update infrastructure screen measures drift and clipping only. Compare SFT-1 and the final models on the same 250 held-out questions under all four budgets, one greedy answer each. Report SQL execution accuracy, thinking-budget adherence and missing scores. Treat small differences from a ten-update profile as inconclusive.

### What to measure

- Use one wall clock for the whole run. Report startup, first update, updates 2–10, and end-to-end time including the final learner update. For asynchronous throughput, divide elapsed time by completed updates. Adding overlapping stage times double-counts work.
- Record generation, remaining verifier wait, training, rollout transfer, weight transfer, idle time on each device, checkpointing and logging. Count actual answers, generated tokens, excluded groups and trained answers.
- Track sampler and learner versions, token probability ratios, effective clipping, reference KL and gradient norms. In C, a ratio different from one can reflect a real policy change. Compare against the synchronous control before diagnosing an implementation error.
- Count both GPU allocations, CPU verification, memory and startup in dollars per completed update. Report GPU-seconds separately. Keep evaluation and failed attempts visible as separate costs.

## Current scope and resource use

The [local replay](timing_replay.py) uses only the saved 1F timing file. From the repository root, run

```sh
.venv/bin/python -m RL.infrastructure_selection.part_b_gpu_layouts.timing_replay artifacts/rl/1f/1798569796360399000/result.json
```

The replay needs no GPU. The live study uses two simultaneous A10s and a CPU verifier for each split run. At unchanged 1F speeds, nine warm updates would occupy about 624 GPU-seconds for B and 540 for C, before startup, the cold first step, evaluation and additional communication. These are planning estimates. The live measurements are separate from the replay.

## Run the live comparison

Use the locked local Python 3.13 environment with dashboard dependencies. Each of the first two commands launches a paid Modal job in the main environment. It needs the same SFT-1 checkpoint, model export, prompt pool and MySQL fixtures on the sqlgen-sft-data volume as 1F. Keep the launcher open for the handoff from CPU setup to GPU work and local download.

```sh
.venv/bin/modal run --detach -m RL.infrastructure_selection.part_b_gpu_layouts.run --mode sync
.venv/bin/modal run --detach -m RL.infrastructure_selection.part_b_gpu_layouts.run --mode async
```

The [runner](run.py) prepares 539 fixtures for 640 questions before requesting two A10s in one container. The [GPU code](gpu.py) reuses the 1F vLLM engine, streams completed answers to the CPU and trains on length-sorted microbatches of 32 (16 backward passes for 512 answers). All 64 requests enter vLLM before sampling starts. The separate learner thread runs on GPU 1. It reads completed tokens and sampled probabilities from host memory. Host-to-device input preparation is part of training.

The sampler holds an independent copy on GPU 0. Only after both tasks finish does the [scheduler](schedule.py) transfer the current weights to GPU 0, install them, check 123 sampler tensors and clear cached prefixes. Transfer timing includes conversion and checks. Step 5 reloads the checkpoint into a fresh learner and optimizer and checks each state tensor. It does not test recovery from loss of an entire worker.

Each job writes its metrics to a new directory beneath `artifacts/rl/1g/`. The corresponding remote directory is `/rl_experiments/1g-layouts/RUN_ID` on the shared volume. Private SQL and checkpoints stay there. Use the two printed directory names in the local report command.

```sh
.venv/bin/python -m RL.infrastructure_selection.part_b_gpu_layouts.report \
  artifacts/rl/1f/1798569796360399000/result.json \
  artifacts/rl/1g/sync-1798601102303280000/result.json \
  artifacts/rl/1g/async-1798601408893516000/result.json
```

Open `artifacts/rl/1g/index.html`. The timing comparison starts at the second batch submission. In async mode that happens while the learner processes batch 1. The interval ends after the final update and log write. The two-GPU timeline uses host intervals. Gaps include synchronization and other work, so they cannot establish GPU utilization. The comparison against 1F includes a different microbatch size and a newer verifier. Only B versus C isolates the scheduling choice by design.
