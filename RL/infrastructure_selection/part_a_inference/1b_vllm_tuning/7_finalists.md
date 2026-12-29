# 1B.7 · Does graph mode help once the engine is warm?

**Prediction** — Graphs could save launch time after startup, especially for a small model.

**Controlled settings** — [Protocol](README.md). A10, BF16, sampled log probabilities, continuous batching, prefix caching, 128 sequences, 4,096 scheduled tokens and 4,096 fixed 16-token blocks. Compare shuffled panels after one full batch. Each row gives individual results for seeds 142, 242, 342 and mean ± sample SD (n=3).

| Mode | Seconds per 512 | Mean seconds | Tokens/s | Mean tokens/s |
|---|---|---|---|---|
| [Eager](https://modal.com/apps/rl-exp/main/ap-jOapEJDpjxouCpJg7QU5NO) | 22.68, 34.16, 23.90 | 26.91 ± 6.31 | 2196, 1586, 2252 | 2011 ± 370 |
| [Graph](https://modal.com/apps/rl-exp/main/ap-Fmsw2YPcfQjNJR82UJqmRg) | 17.73, 34.46, 23.38 | 25.19 ± 8.51 | 2803, 1568, 2289 | 2220 ± 621 |

**Explanation** — Graph mode saved 1.72 s per batch on average, mostly on panel 142. Initialization, short warm-up and the first full batch took 45.03 + 45.12 + 37.58 s versus 23.47 + 45.25 + 18.44 s eager. At these means, the extra 40.57 s takes about 24 further batches to recover. Carry graph mode into the long-run GPU comparison and keep eager as a short-run control.

**Limitations** — Three panels do not establish a reliable advantage. Panel 242 hit the length limit in both modes. Its final five answers took 11.52 s eager and 12.16 s graph. The comparison does not measure learning or weight refresh.

**Next experiment** — Check the paired submission orders before choosing the GPU comparison workload.
