# 1C · Which GPU minimizes rollout cost?

Use the [original matched baseline](../1b_vllm_tuning/9_matched_baseline.md) unchanged. The historical A10 comparison already contains the required warm-up and three measured batches. Run only missing GPUs from the repo root in the locked environment. Each Modal command spends compute. The last command rebuilds the [local comparison](../../../../artifacts/rl/1c/index.html) and individual traces offline.

```sh
.venv/bin/modal run -m RL.infrastructure_selection.part_a_inference.baseline --setting matched_baseline --gpu L4
.venv/bin/modal run -m RL.infrastructure_selection.part_a_inference.baseline --setting matched_baseline --gpu L40S
.venv/bin/python -m RL.infrastructure_selection.part_a_inference.hardware
```

Measure seconds to complete all 512 answers, total generated tokens divided by total seconds, and mean sampled GPU activity. Weight the three panels equally for mean latency and activity. Keep queue time outside the device measurements. Charge initialization, short warm-up and the first full batch once per engine when estimating benchmark spend. Keep them separate from warm batch cost.

At [Modal list rates](https://modal.com/pricing) on 29 December 2026, the assumed four physical CPU cores and 16 GiB cost $0.00008792/s. Add $0.000206 for L4, $0.000275 for A10 or $0.000553 for L40S each second. The function requests 2–4 cores. Four is the planning estimate. With this assumption, L4 must average below 30.13 s and L40S below 13.82 s to beat the A10's warm cost.

The [128-sequence follow-up](128_sequences.md) uses `.venv/bin/modal run -m RL.infrastructure_selection.part_a_inference.baseline --setting matched_128 --gpu L40S`. Rebuild the same dashboard after collecting it.
