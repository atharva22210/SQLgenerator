# 1E.3 · Where does the trainer spend its time?

**Question.** Can we reduce time per optimizer step by changing microbatch size and grouping similar lengths while preserving the 512-response objective?

**Prediction.** Increasing the microbatch should reduce launch overhead. Sorting should reduce padding, particularly for larger batches. Neither guarantees a faster step.

**Controlled settings.** [A10 run](https://modal.com/apps/rl-exp/main/ap-OgJvzbw4z3cQ1aLRPjqVky) · [Local dashboard](../../../../artifacts/rl/1e3/1798557857524023000/results.html) · [1E.2 settings](../exp_1e2_grpo_correctness/README.md). Every replay reset to SFT-1 and fresh AdamW states. We reused the same 53,100 answer tokens and 91,852 unpadded input positions. We computed K=8 advantages first, then optionally sorted by prompt plus answer length. No packing, new sampling, checkpoint writes or SQL scoring. All configurations include entropy and post-update diagnostics.

**Measured results.** One initial warm-up took 7.46 s. After one separately instrumented pass, we timed two passes without hooks in opposite orders. These are repeats on one fixed batch, not independent seeds.

| Responses | Order | Seconds 1 / 2 | Mean s | Input tokens/s | Padding | Peak GiB |
|---:|---|---|---:|---:|---:|---:|
| 8 | Original | 6.196 / 6.305 | 6.251 | 14,695 | 12.11% | 2.50 |
| 8 | Sorted | 6.089 / 6.298 | 6.193 | 14,831 | 1.29% | 2.52 |
| 16 | Original | 5.030 / 5.042 | 5.036 | 18,238 | 24.21% | 3.96 |
| 16 | Sorted | 4.312 / 4.314 | 4.313 | 21,296 | 2.95% | 4.07 |
| 32 | Original | 5.378 / 5.392 | 5.385 | 17,057 | 33.68% | 6.97 |
| 32 | Sorted | 4.123 / 4.123 | 4.123 | 22,279 | 6.07% | 7.18 |
| 64 | Original | 5.789 / 5.797 | 5.793 | 15,856 | 41.66% | 12.76 |
| 64 | Sorted | 4.203 / 4.202 | 4.202 | 21,857 | 12.11% | 13.30 |
| 128 | Both | Out of memory | — | — | — | — |

| CUDA stream interval | Original 8 (s) | Sorted 32 (s) |
|---|---:|---:|
| Backward | 2.463 | 1.587 |
| Reference forward | 1.209 | 0.818 |
| Policy forward | 1.160 | 0.747 |
| Post-update scoring | 1.158 | 0.753 |
| Entropy | 0.094 | 0.095 |
| Preparation | 0.086 | 0.057 |
| GRPO loss | 0.059 | 0.021 |
| AdamW, clipping and remaining metrics | 0.020 | 0.017 |

**Explanation.** The three forward passes and backward account for about 95% of the original step. Sorting alone barely changed time at eight. At 32 it cut 1.26 s versus original order. This result motivated 32 sorted responses × 16 accumulation steps for the first integrated test. It saved 34% of warm step time and used much less memory than 64. The optional post-update pass is the largest monitoring expense.

**Limitations.** CUDA events measure stream intervals including host dispatch gaps. They do not identify individual kernel bottlenecks. The original 7.19 s smoke measurement was a first update. One panel with a longest answer of 320 tokens cannot establish memory fit for 1,536-token answers or a colocated sampler. BF16 changed the gradients slightly. Sorted 32 had cosine 0.999630, relative L2 error 2.72% versus the warm-up gradient and an absolute loss difference of 0.0000495. The FP32 toy test checks equivalence independently of GPU rounding. No learning outcome was measured.

**Next experiment.** Check memory with the sampler resident and a long response before committing to 32 for integrated profiling. Sorted 16 remains a lower-memory alternative.
