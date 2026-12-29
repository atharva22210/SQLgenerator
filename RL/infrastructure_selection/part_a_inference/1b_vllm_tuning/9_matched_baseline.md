# Did tuning improve throughput on identical prompt sets?

**Question and prediction** — Would the selected configuration beat the original 1A baseline? We expected fewer returned scores, higher concurrency and CUDA graphs together to reduce batch time.

**Controlled settings** — [Original settings rerun](https://modal.com/apps/rl-exp/main/ap-WwBbIg7b6OSR5QMq5X6G36) versus [saved tuned run](https://modal.com/apps/rl-exp/main/ap-Fmsw2YPcfQjNJR82UJqmRg). Launch with the [1B protocol](README.md) and setting `matched_baseline`. Both used A10, the short warm-up and a full seed-42 batch before measurement. Exact ordered prompts, IDs, budgets and sampling seeds matched on all three shuffled panels. Each contained 64 questions × 8 answers. Baseline used eager, 64 sequences and top five. Tuned used graph mode, 128 and sampled scores only.

| Seed | Baseline s | Tuned s | Baseline tokens/s | Tuned tokens/s | Baseline tokens | Tuned tokens |
|---|---:|---:|---:|---:|---:|---:|
| 142 | 19.23 | 17.73 | 2584 | 2803 | 49703 | 49700 |
| 242 | 30.49 | 34.46 | 1766 | 1568 | 53854 | 54032 |
| 342 | 23.48 | 23.38 | 2273 | 2289 | 53370 | 53526 |
| Mean ± sample SD (n=3) | 24.40 ± 5.69 | 25.19 ± 8.51 | 2208 ± 413 | 2220 ± 621 | | |

**Explanation** — Across 1,536 responses per arm, baseline took 73.21 s (2,144 tokens/s) and tuned took 75.57 s (2,081 tokens/s). The loss on 242 outweighed both gains. The equal-weight mean of per-panel rates slightly favors tuned but ignores how long each rate was sustained. Both had one length stop on 242.

**Limitations** — Three panels, separate containers, and slightly different sampled answers. The tuned engine also ran reordered batches between some measurements. No reliable improvement established. The new function's measured phases cost an estimated $0.06 before external overhead.

**Next experiment** — Keep the original A10 configuration as the reference for GPU comparisons. Include sampled-only scores as a separate candidate if needed for training.
