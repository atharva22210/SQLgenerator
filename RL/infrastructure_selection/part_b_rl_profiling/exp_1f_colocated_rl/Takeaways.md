# 1F · Can one A10 run the whole loop?

[Jump to the completed ten-update run](#completed-rerun-on-30-december-2026) · [How to reproduce](README.md)

## Question

Can ten consecutive synchronous updates maintain sampler agreement and resume from step 5? Where does the time go? What does that imply for a cycle covering all four budgets?

## Prediction

Generation should dominate warmed updates. Streaming rewards should hide much of the two seconds of CPU work. The [1E3 replay](../exp_1e3_trainer_efficiency/Takeaways.md) suggested a sorted microbatch of 32. Its longest response was 320 tokens.

## Initial attempts with a 1,536-token cap

SFT-1, seed 42, 64 questions per step, K=8, four balanced budgets, 1,536 answer cap, one AdamW update per rollout. See [execution details](README.md), [sampler](gpu.py) and [trainer](../exp_1e2_grpo_correctness/trainer.py). The reference stays fixed. Measure post-update policy movement every fifth step.

## Measured results

The [first launch](https://modal.com/apps/rl-exp/main/ap-wyKEZdHQq0B76b9bnoZYWl) disconnected. The [32-answer attempt](https://modal.com/apps/rl-exp/main/ap-QcooQYJgwASIg9o2vlIpfH) exhausted A10 memory in training before the first update completed.

The [16-answer retry](https://modal.com/apps/rl-exp/main/ap-QtTcezWaoKUEnoWZvCgeg8) completed update 1 before preemption. Its saved history is in sqlgen-sft-data under rl_experiments/1f-colocated/1798562767540553000. It generated 53,671 tokens in 139.24 s. CPU verification took 2.03 s with 0.23 s left to wait. Training took 4.12 s and refresh 0.013 s. Peak allocated memory was 13.35 GiB. The mean learner/sampler probability ratio was 0.999976. One of 512 answers reached the cap.

The [next attempt](https://modal.com/apps/rl-exp/main/ap-be1w20NFnanpbzwo7RjcTw) stopped at update 4 when MySQL error 1327 was treated as an outage. The [following attempt](https://modal.com/apps/rl-exp/main/ap-20zOPEuHK5AqkYcDxYrpyb) passed the step 5 restore test but an unresolved parser error blocked step 6. Its [first five updates](../../../../artifacts/rl/1f/1798564705268020000/index.html) are a separate partial run. We kept those timings out of the completed profile.

## Explanation

The trainer and sampler now share memory. Dense padding expands an entire microbatch to its longest sequence. The same first panel on retry contained a much longer answer than the replay. We did not capture allocations by component during the failed step, so their exact contributions remain unknown.

## Limitations

A single cold step cannot establish steady throughput. The run uses training data and does not measure generalization. An in-process restore tests saved model and optimizer state only.

## Next experiment

The [streaming comparison](Interface.md), [length audit](Lengths.md) and [verifier review](Verifier.md) informed the rerun below.

## Completed rerun on 30 December 2026

### Question and prediction

Would budget-specific limits remove extreme tails while keeping all known correct examples within bounds? Would the verifier isolate failures and let the run pass update 6?

### Initial attempts with a 1,536-token cap

[Modal run](https://modal.com/apps/rl-exp/main/ap-bbjd02Rtr6ykV9HzUF5YMd) · [Dashboard](../../../../artifacts/rl/1f/1798569796360399000/index.html) · [Measurements](../../../../artifacts/rl/1f/1798569796360399000/result.json) · [Limits](Lengths.md) · [API comparison](Interface.md) · [Verifier](Verifier.md). One NVIDIA A10, PyTorch 2.8.0+cu128, microbatch 16 sorted by input length, baseline sampling and overlapping verification. The four-prompt warm-up generated up to 64 tokens each for eight answers per prompt. It is part of startup. This rerun evaluates the combined setup. The separate interface comparison used the original 1,536 cap.

### Measured results

Ten optimizer steps completed on 640 questions and 5,120 sampled answers, 532,578 generated tokens. The full job took 615.17 seconds from the local entrypoint, including CPU preparation (80.66 s), GPU startup (91.42 s including 68.29 s warm-up), provisioning and synchronization. The first update took 117.45 s before logging, including 66.19 s of generation and 47.43 s waiting for verification. CPU scoring itself took 2.42 s. The remaining delay was outside the scoring timer and its precise cause is unresolved.

| Seconds per update | Mean over updates 2–10 |
|---|---:|
| Generation | 28.79 |
| Remaining verifier wait | 0.18 |
| Training including periodic extra scoring | 3.71 |
| Weight refresh | 0.013 |
| Logging | 0.80 |
| Checkpoint and restore averaged across all nine | 1.15 |
| Total including logging and checkpoint work | 34.65 |

The seven warm updates without checkpointing averaged 32.55 seconds before logging. Generation ranged from 26.12 to 30.29 seconds across the nine warm updates. Peak allocated memory was 8.47 GiB. Each refresh checked 123 tensors and cleared the prefix cache. Mean learner/sampler ratios ranged from 0.999927 to 1.000153. The step 5 restore matched policy and optimizer state exactly and step 6 completed. There was no preemption in this successful run.

Ten answers reached their caps (2 zero, 3 low, 2 medium, 3 high). All ten were incomplete, scored zero and stayed in their groups. One other answer triggered a database retry and remained unscored. Its group was withheld, leaving 5,112 answers in training. No parser replay was required. The run handled one 1327 and five 1525 errors. The unresolved answer was MySQL [3029](https://dev.mysql.com/doc/mysql-errors/8.0/en/server-error-reference.html#error_er_aggregate_order_non_agg_query), an invalid use of an aggregate in ORDER BY. The shared verifier now classifies that candidate error as invalid. This change was tested locally after launch and did not alter the recorded run.

### Explanation and limitations

The verifier processed answers for 2.48 s per warm update but only 0.18 s remained after generation. Generation dominates. Shorter caps prevented 1,536-token completions. The change in runtime cannot be attributed solely to caps because warm-up, sampled outputs and verifier behavior changed. This single trajectory does not measure generalization or establish learning gains.

At [Modal list rates](https://modal.com/pricing), the completed profile alone is approximately $0.23 using 522.07 GPU seconds at $0.00036292/s including up to four CPU cores and 16 GiB, plus 615.17 seconds for a 4-core, 8 GiB verifier at $0.00007016/s. This is a compute estimate, excluding separate diagnostics, failed launches and any idle billing. A rough four-budget cycle would take 59 minutes and $1.51 if costs scale similarly. This assumes 4 × 24 updates with four partial batches priced as full, 33.50 s per warm update including logging before checkpointing, a 4.07 s save every five steps, one first-update delay and the observed startup. Full-pool fixture setup, partial-batch training, interruptions and evaluation remain unmeasured.

### Next experiment

Retain incremental scoring and the four caps as the single-GPU baseline. Before longer training, measure the cause of the first verifier wait and monitor cap hits as the policy changes.

### Reading the learning diagnostics

The [local learning dashboard](../../../../artifacts/rl/1f/1798569796360399000/learning.html) shows how much the policy changed. The learning rate rose from 5e-7 to 1e-6 on step 2. The KL penalty coefficient was 0.01. The pre-clipping gradient norm ranged from 0.135 to 0.202, below the threshold of 1. Reference KL rose from zero to 0.000302 nats per token. Rescoring the same answers before and after steps 5 and 10 gave estimated update KL values of 0.000067 and 0.000056 respectively.

The sampler agreement ratio compares two implementations before training. It cannot measure how far the optimizer moved the policy. The two rescored points measure that movement directly on sampled tokens. Neither series tells us whether SQL improved on unseen questions. Compare learning settings on the same held-out examples before selecting a rate or penalty.
