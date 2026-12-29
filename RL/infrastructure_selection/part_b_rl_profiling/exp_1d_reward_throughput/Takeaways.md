# Can four verifier workers keep up with A10?

**Prediction** — Four workers should exceed the [A10 baseline](../../part_a_inference/1c_gpu_comparison/Takeaways.md) of 512 answers per 24.40 s (21/s).

**Controlled settings** — [CPU run](https://modal.com/apps/rl-exp/main/ap-iFi7kAbgeVIxzxWjANcKpe) · [protocol](README.md) · [saved SFT-1 responses](../../../external_source_profile/business_pool/takeaways.md). Seed 42, 13 Gretel and 3 Shop training questions per budget, K=8. Four CPUs, 8 GiB, four workers, 1 s query limit, 20,000 rows. One 512-answer set replayed four times, no inference or trainer. Archive loading, 59 fixtures and fresh reference setup took 40.92 s combined.

| Answers per submission | Seconds in run order | Mean seconds | Answers/s |
|---|---|---:|---:|
| 128 | 2.581, 2.504 | 2.542 | 201 |
| 32 | 2.739, 2.793 | 2.766 | 185 |

**Explanation** — Both sizes exceeded generation rate. Of the summed instrumented worker time across four replays, database execution including retries took 38.06 s, SQL checks 1.94 s, extraction 0.46 s and equality 0.03 s. These durations overlap across threads. Reuse a warm verifier before tuning workers. With A10 arrival traces for seeds 142, 242 and 342 the simulated waits were 0.67–0.69 s for 128 and 0.16–0.17 s for 32 on every panel. Only the last submission remained in each simulation.

**Reward check** — All four vectors matched the raw archive. Each had 141 matches, 216 mismatches, 141 invalid, 12 unsafe and two unavailable. Positions 392 and 395 (zero-based) belong to one group. Both returned mysql_unavailable_1525. The [historical aggregate correction](../../../external_source_profile/final_business/profile.py) counts these as invalid generated values with reward zero. The service returned None at the time. [1F](../exp_1f_colocated_rl/Verifier.md) later classified confirmed candidate errors as zero.

**Limitations** — One repeated sample, no transport, separate arrival traces, subset of fixtures. The existing blocking generation interface would need live answer delivery for overlap. Cold setup for the entire training pool remains unknown.

**Next experiment** — [1E.2](../exp_1e2_grpo_correctness/README.md) tested the reward handoff. The live [1F run](../exp_1f_colocated_rl/Takeaways.md) then measured residual wait including transport.
