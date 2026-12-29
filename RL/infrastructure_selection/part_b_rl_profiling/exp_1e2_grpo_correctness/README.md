# 1E.2 · One GRPO update

**Question.** Can the native SFT-1 trainer use vLLM answers and MySQL rewards, update the policy once, and recover the saved state and metrics?

**Prediction.** The frozen reference and initial native policy should give identical scores. Trainer/sampler ratios should cluster around one as in [Experiment 0](../../../vllm_rollout_correctness/Takeaways.md). The first warm-up step should move parameters without changing the reference.

## Reproduce

Use the locked local Python 3.13 environment with the dashboard group. Both Modal commands use paid compute in the main environment. Collection runs vLLM 0.11.0 on Python 3.12 and verifies on a separate, network-blocked MySQL CPU worker. Training uses the shared Python 3.13 image. Each compute function has a 300-second timeout and no automatic input retries. Queueing is separate.

```sh
.venv/bin/python -m unittest discover -s tests -p test_grpo_smoke.py
.venv/bin/modal run -m RL.infrastructure_selection.part_b_rl_profiling.exp_1e2_grpo_correctness.collect
.venv/bin/modal run -m RL.infrastructure_selection.part_b_rl_profiling.exp_1e2_grpo_correctness.smoke
```

The collection command reuses completed stages in `sqlgen-sft-data:/rl_experiments/1e2-sft1-v1`. The private sample stores prompt IDs, answer IDs, sampled log probabilities and finish reasons. The verified batch adds judgments. As in the [business pool recovery](../../../external_source_profile/final_business/Takeaways.md), an extracted generated query rejected with MySQL 1525 gets zero with the original failure recorded. Other unavailable scores halt the update. This describes the original run. The shared verifier now recognizes this candidate error directly.

Each smoke invocation starts from SFT-1 and writes a separate checkpoint with model, AdamW state, RNGs, update, rollout identity and history. Only scalar history comes back to the laptop. Rebuild local Plotly and TensorBoard views with `.venv/bin/python -m RL.infrastructure_selection.part_b_rl_profiling.exp_1e2_grpo_correctness.report artifacts/rl/1e2/UPDATE_DIRECTORY` using the printed directory.

## What counts as a correct update?

With seed 42 use the [A10 baseline](../../part_a_inference/1a_baseline/README.md). For each of 64 questions, center eight binary rewards and divide by the population standard deviation plus 1e-8. Constant groups have zero advantage. Each answer contributes the mean of its token losses divided by 512. Keep EOS when generated, ignore prompts and right padding. No packing, bucketing or activation checkpointing.

Accumulate 64 microbatches of eight with BF16 autocast and FP32 parameters. Use sampled vLLM scores as the old policy, clipping at 0.8 and 1.2. Add the sampled reference KL penalty with coefficient 0.01. Clip the accumulated gradient norm at 1 and step AdamW once (betas 0.9 and 0.999, no decay). Two-update linear warm-up gives 5e-7 on update one and 1e-6 thereafter.

The pre-update ratio compares native and vLLM probabilities. The post-update ratio compares the native model with itself before the step. Update KL estimates old-to-new movement on the sampled tokens. Token diagnostics average over generated positions, whereas the loss weights answers equally. Timing includes reference scoring, training and a diagnostic rescore. One point cannot establish accuracy improvement or forgetting.

## Inspect the one-update dashboard

The [interactive snapshot](../../../../artifacts/rl/1e2/update-1798557060876817865/dashboard.html) uses the saved batch for the two histograms. With only history present, the offline report falls back to scalar values and four single points. To reproduce this snapshot, place the matching private batch alongside the history and rerun the renderer. Keep the raw batch in ignored artifacts.

```sh
.venv/bin/modal volume get sqlgen-sft-data /rl_experiments/1e2-sft1-v1/batch.json artifacts/rl/1e2/update-1798557060876817865/batch.json
.venv/bin/python -m RL.infrastructure_selection.part_b_rl_profiling.exp_1e2_grpo_correctness.report artifacts/rl/1e2/update-1798557060876817865
```

The questions chart counts groups by correct responses out of eight. The lengths chart counts individual responses and filters by thinking budget. The green ratio band shows the first to 99th percentile. Only summary statistics were saved for ratios, so a full ratio distribution cannot be recovered. The interactive page omits prompt IDs, SQL and sampled token IDs.

[Measured results](Takeaways.md) · [Next, replay the same batch at different microbatch sizes](../exp_1e3_trainer_efficiency/README.md)
