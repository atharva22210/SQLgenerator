# 1E.2 · Can one real GRPO update be reproduced and inspected?

**Question and prediction** — With a fresh SFT-1 policy, expect identical native reference scores, near-unit native/vLLM ratios, a nonzero parameter change, and a reloadable optimizer.

**Controlled settings** — 29 Dec 2026 · [Protocol](README.md) · [Sampling and verification](https://modal.com/apps/rl-exp/main/ap-DrK9l5MmKl05zkOxzjx8wN) · [A10 trainer](https://modal.com/apps/rl-exp/main/ap-wCLYoVjInlVGUkOQXOSg90) · [Local dashboard](../../../../artifacts/rl/1e2/update-1798557060876817865/dashboard.html). One seed-42 training panel. 64 groups × 8 responses, 64 accumulated microbatches of eight, one AdamW step at 5e-7. No sequence packing or bucketing.

**Measured results**

| Check | Result |
|---|---:|
| Correct before training | 191 / 512 |
| Mixed, all right, all wrong | 40, 3, 21 groups |
| Scored answer tokens / unpadded input positions | 53,100 / 91,852 |
| Format / budget adherence / parseable SQL | 99.22% / 89.26% / 90.04% |
| Truncations / MySQL 1525 corrections | 0 / 0 |
| Mean native/sampler ratio ± population SD | 1.000070 ± 0.016063 |
| Outside ±5% / outside [0.8, 1.2] / effective clips | 1,566 / 6 / 1 tokens |
| Reference KL before step / sampled update KL | 0 / 0.0000614 nats per token |
| Loss / gradient norm before clipping | −0.0000413 / 0.1643 |
| Parameter change L2 | 0.003114 |
| Update including diagnostic rescore / peak PyTorch allocation | 7.19 s / 2.32 GiB |
| Padding fraction | 12.11% |

**Explanation** — The [Experiment 0](../../../vllm_rollout_correctness/Takeaways.md) ratio spread was similar. Six tokens crossed the ratio limits, but only one changed the surrogate loss because clipping depends on advantage direction. The near-zero loss is consistent with group centering. The nonzero gradient and parameter change confirm an update. The reference stayed unchanged. Model and AdamW tensors restored exactly. Local replay verified 43 TensorBoard tags and four serialized Plotly points against JSONL.

**Limitations** — One update cannot establish a learning trend. No post-update SQL generation, validation or forgetting evaluation. The timed section excludes collection, verification and checkpoint I/O. Separate sampler and trainer allocations. A failed initial launch imported CPU dependencies in the sampler. The corrected collection completed despite a final log-stream timeout. No billing total verified.

**Next experiment** — After review, reuse the private batch for execution comparisons. Keep the reference, initial weights, sample identities and effective batch fixed.
