# 1D · CPU reward replay

Could CPU verification keep up with a GPU generating 512 answers? We replayed the same answers four times, submitting either 32 or 128 answers per call. Both bars measure the time to score **all 512**. The second chart estimates how much work would remain if we sent answers while generation was running.

[Measured results](Takeaways.md) · [Live overlap test](../exp_1f_colocated_rl/Interface.md)

## Reproduce the historical comparison

Run from the repository root with the locked Python environment. The first command runs one paid CPU function in Modal main. The second uses the printed JSON path and the four existing [matched A10 traces](../../part_a_inference/1b_vllm_tuning/9_matched_baseline.md) locally.

```sh
.venv/bin/modal run -m RL.infrastructure_selection.part_b_rl_profiling.exp_1d_reward_throughput.replay
.venv/bin/python -m RL.infrastructure_selection.part_b_rl_profiling.exp_1d_reward_throughput.reward_report artifacts/rl/1d/1798550983511784000.json
```

The [local plots](../../../../artifacts/rl/1d/1798550983511784000.html) separate measured scoring from simulated overlap. The simulator fills each submission in completion order and waits for the preceding submission to return. It assumes archived CPU service times transfer to different prompts. Live RPC and rollout streaming are unmeasured.

The saved JSON contains the ordered question and budget manifest, per-submission seconds, reward vectors, raw archive discrepancies and stage totals. Temporary MySQL fixtures and references stay inside the network-blocked worker.

## Interpreting a fresh replay

The historical report expects exactly the archived rewards. In the original run two answers were unscored with MySQL 1525. The [current verifier](../exp_1f_colocated_rl/Verifier.md) returns zero for that confirmed candidate error. The renderer deliberately stops on any difference from the archive. Use the saved JSON to reproduce the historical chart. A new replay can report mismatches even when the updated verifier behaves correctly.
