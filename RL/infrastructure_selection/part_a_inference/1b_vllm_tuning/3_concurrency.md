# 1B.3 · Does scheduling more answers improve throughput?

**Prediction** — More concurrent work should help until scheduling or tail costs offset gains.

**Controlled settings** — Sampled-only scores, eager execution and 4,096 scheduled tokens. Each new A10 engine runs the same seeded panel twice.

| Sequence cap and source | First seconds | Second seconds | Last five seconds, first / second | Peak sampled GiB |
|---|---:|---:|---:|---:|
| [64](1_scores.md), already warm | 20.25 | 21.67 | 0.44 / 0.47 | 1.38 |
| [128](https://modal.com/apps/rl-exp/main/ap-cEB0gpsOpRFFpVhDb94fZn) | 20.02 | 18.31 | 4.97 / 0.75 | 1.40 |
| [256](https://modal.com/apps/rl-exp/main/ap-vOzmvAmfALJLi3yY6RLiIt) | 20.87 | 19.04 | 4.32 / 0.72 | 1.51 |
| [512](https://modal.com/apps/rl-exp/main/ap-h0IJekcZn8OwrdaXKJkCML) | 15.32 | 23.50 | 4.78 / 0.44 | 1.75 |

**Explanation** — 128 had the lowest two-run average (19.16 s). The fastest individual run was at 512, which also had the slowest repeat. Increasing the cap did not reliably speed up generation.

**Limitations** — One panel and two timings each. The 64 control ran after another full batch. Tail differences across successive batches suggest first-use overhead, but these timings cannot establish its cause.

**Next experiment** — Use 128 as a provisional screening point and vary the token budget. Check repeat timings separately.
