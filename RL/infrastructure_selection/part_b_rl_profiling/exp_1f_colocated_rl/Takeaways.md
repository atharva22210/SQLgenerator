# 1F · Can one A10 run the whole loop?

**Question.** In 1E.3 the trainer replayed saved answers on a GPU by itself. In a real run, vLLM must stay on the GPU, generate fresh answers after each update and use the latest weights. Could one A10 sustain that loop for ten updates, recover from a checkpoint and keep the cost of a full training cycle manageable?

**Prediction.** Generation should take the most time. If the CPU started checking answers as they finished, most verification work should finish before the last answer arrived. The [1E.3 replay](../exp_1e3_trainer_efficiency/Takeaways.md) suggested training on 32 answers at a time.

## Initial attempts with a 1,536-token cap

Each update began with 64 new questions, evenly split across four thinking budgets. vLLM sampled eight answers per question. The CPU checked completed answers in batches of 32 while generation continued. Once scores were available, the trainer grouped answers of similar length, made one optimizer update and copied the new weights into vLLM.

**Memory.** The first training step ran out of memory with 32 answers per microbatch. The longest answer in 1E.3 was 320 tokens. On retry, one answer reached 1,536. Padding makes every row in a microbatch as long as its longest sequence, and vLLM now occupied GPU memory too. We could not separate their contributions to the failure. Reducing the training microbatch to 16 let us keep the same 512 sampled answers per update.

**Generation time.** The first retry spent 139.24 seconds generating one batch. Was sending answers to the verifier slowing us down? On two matched sets of questions, [streaming with verification](Interface.md) averaged 28.37 seconds after warm-up, compared with 29.08 seconds for streaming alone. We kept the overlap. The two sets were too few to establish a speed advantage.

**Long answers.** The longest of 1,481 reference queries was 129 tokens. We allowed 256 tokens for SQL, formatting and the stop token, then added the requested thinking allowance. That gave total limits of **256, 311, 335 and 768** for zero, low, medium and high. In the [archive of 4,096 answers](Lengths.md), all nine answers that would have hit these limits were incorrect.

**Scoring failures.** An invalid SQL variable stopped one attempt at update 4. A parser failure blocked another at update 6. We changed the [verifier](Verifier.md) to give a known invalid query zero. If it still could not assign a reliable score after retrying, we withheld that question's eight answers. This protects the comparisons within each group from an invented reward.

## Completed rerun on 30 December 2026

**Controlled settings.** We started from SFT-1 with seed 42 and a frozen reference. We ran vLLM and PyTorch 2.8.0+cu128 on one A10, using the revised caps and 16-answer training microbatches. We rescored answers after updates 5 and 10 to measure policy changes. GPU startup included a four-prompt warm-up with eight answers per prompt, each capped at 64 tokens.

**Measured results.** All ten updates completed. **Generation accounted for 28.79 of the 34.65 seconds per update after the first step.** The CPU spent 2.48 seconds checking answers on average, but only 0.18 seconds remained on the critical path after generation finished.

| Seconds per update | Mean over updates 2–10 |
|---|---:|
| Generation | 28.79 |
| Remaining verifier wait | 0.18 |
| Training including periodic extra scoring | 3.71 |
| Weight refresh | 0.013 |
| Logging | 0.80 |
| Checkpoint and restore averaged across all nine | 1.15 |
| Total including logging and checkpoint work | 34.65 |

**Why the first update is separate.** The full job took 615.17 seconds, including CPU preparation (80.66 s), GPU startup (91.42 s including 68.29 s of warm-up), provisioning and synchronization. Update 1 alone took 117.45 seconds before logging. Generation took 66.19 seconds and we waited another 47.43 seconds for verification. CPU scoring itself took only 2.42 seconds. The cause of the extra wait remains unresolved.

The seven warm updates without checkpointing averaged 32.55 seconds before logging. Generation ranged from 26.12 to 30.29 seconds across the nine warm updates. Peak allocated memory was 8.47 GiB.

**Did the trainer and sampler stay in sync?** Each refresh checked 123 tensors and cleared the prefix cache. Mean learner/sampler ratios ranged from 0.999927 to 1.000153. The step 5 restore matched policy and optimizer state exactly and step 6 completed. There was no preemption in this successful run.

**Which answers contributed to training?** Across 640 questions we sampled 5,120 answers containing 532,578 tokens. Ten answers reached their caps (2 zero, 3 low, 2 medium, 3 high). All ten were incomplete, scored zero and stayed in their groups. One other answer triggered a database retry and remained unscored. Its group was withheld, leaving 5,112 answers in training. No parser replay was required. The run handled one 1327 and five 1525 errors. The unresolved answer was MySQL [3029](https://dev.mysql.com/doc/mysql-errors/8.0/en/server-error-reference.html#error_er_aggregate_order_non_agg_query), an invalid use of an aggregate in ORDER BY. The shared verifier now classifies that candidate error as invalid. This change was tested locally after launch and did not alter the recorded run.

### What would a full cycle cost?

At [Modal list rates](https://modal.com/pricing), the completed profile alone is approximately $0.23 using 522.07 GPU seconds at $0.00036292/s including up to four CPU cores and 16 GiB, plus 615.17 seconds for a 4-core, 8 GiB verifier at $0.00007016/s. This is a compute estimate, excluding separate diagnostics, failed launches and any idle billing. A rough four-budget cycle would take 59 minutes and $1.51 if costs scale similarly. This assumes 4 × 24 updates with four partial batches priced as full, 33.50 s per warm update including logging before checkpointing, a 4.07 s save every five steps, one first-update delay and the observed startup. Full-pool fixture setup, partial-batch training, interruptions and evaluation remain unmeasured.

### Reading the learning diagnostics

The [local learning dashboard](../../../../artifacts/rl/1f/1798569796360399000/learning.html) shows how much the policy changed. The learning rate rose from 5e-7 to 1e-6 on step 2. The KL penalty coefficient was 0.01. The pre-clipping gradient norm ranged from 0.135 to 0.202, below the threshold of 1. Reference KL rose from zero to 0.000302 nats per token. Rescoring the same answers before and after steps 5 and 10 gave estimated update KL values of 0.000067 and 0.000056 respectively.

The sampler agreement ratio compares two implementations before training. It cannot measure how far the optimizer moved the policy. The two rescored points measure that movement directly on sampled tokens. Neither series tells us whether SQL improved on unseen questions. Compare learning settings on the same held-out examples before selecting a rate or penalty.

**Limitations.** We changed the caps, warm-up and verifier together. We cannot assign the change in runtime to any one of them. Reloading a checkpoint within a running job also leaves recovery after losing the GPU untested.

**Next experiment.** Keep the 16-answer microbatch, overlapping verification and four caps as the baseline. Use the same held-out questions to compare learning rates and KL penalties. Continue tracking the initial verifier delay and how often answers hit the cap.

### Run records

**Completed run.** [Modal run](https://modal.com/apps/rl-exp/main/ap-bbjd02Rtr6ykV9HzUF5YMd) · [Dashboard](../../../../artifacts/rl/1f/1798569796360399000/index.html) · [Measurements](../../../../artifacts/rl/1f/1798569796360399000/result.json) · [Limits](Lengths.md) · [API comparison](Interface.md) · [Verifier](Verifier.md) · [Execution settings](README.md) · [Sampler](gpu.py) · [Trainer](../exp_1e2_grpo_correctness/trainer.py)

**Earlier attempts.** These timings are excluded from the completed profile.

The [first launch](https://modal.com/apps/rl-exp/main/ap-wyKEZdHQq0B76b9bnoZYWl) disconnected. The [32-answer attempt](https://modal.com/apps/rl-exp/main/ap-QcooQYJgwASIg9o2vlIpfH) exhausted A10 memory in training before the first update completed.

The [16-answer retry](https://modal.com/apps/rl-exp/main/ap-QtTcezWaoKUEnoWZvCgeg8) completed update 1 before preemption. Its saved history is in sqlgen-sft-data under rl_experiments/1f-colocated/1798562767540553000. It generated 53,671 tokens in 139.24 s. CPU verification took 2.03 s with 0.23 s left to wait. Training took 4.12 s and refresh 0.013 s. Peak allocated memory was 13.35 GiB. The mean learner/sampler probability ratio was 0.999976. One of 512 answers reached the cap.

The [next attempt](https://modal.com/apps/rl-exp/main/ap-be1w20NFnanpbzwo7RjcTw) stopped at update 4 when MySQL error 1327 was treated as an outage. The [following attempt](https://modal.com/apps/rl-exp/main/ap-20zOPEuHK5AqkYcDxYrpyb) passed the step 5 restore test but an unresolved parser error blocked step 6. Its [first five updates](../../../../artifacts/rl/1f/1798564705268020000/index.html) are a separate partial run. We kept those timings out of the completed profile.
