# 1B.4 · Which token budget clears a batch fastest?

**Prediction** — Larger prefill chunks could reduce admission time, with little impact once decoding dominates.

**Controlled settings** — A10, eager, sampled scores, 128 sequences, fixed cache. Same seed-42 questions, two timings per engine.

| Scheduled token cap and source | First seconds | Second seconds | Mean seconds |
|---|---:|---:|---:|
| [2,048](https://modal.com/apps/rl-exp/main/ap-juHtMKgn0iEdw1UPfjk9cu) | 24.73 | 19.88 | 22.31 |
| [4,096](3_concurrency.md) | 20.02 | 18.31 | 19.16 |
| [8,192](https://modal.com/apps/rl-exp/main/ap-uqpiLZRbfhfltWS600vUjE) | 25.11 | 21.23 | 23.17 |
| [16,384](https://modal.com/apps/rl-exp/main/ap-G1RnPQBiu87UCksGQr8JdX) | 19.80 | 24.35 | 22.07 |

**Explanation** — Retain 4,096. Larger budgets did not reliably help the complete batch.

**Limitations** — The same panel was used twice per configuration and performance varied even at fixed settings. These measurements include decode and cannot isolate prefill.

**Next experiment** — Compare fixed and automatic cache capacity.
