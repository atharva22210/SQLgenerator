# Which GPU finishes the baseline rollout most cheaply?

**Prediction** — L40S may be faster, but it needs to average under 13.82 s to beat A10 at the [assumed rates](README.md).

**Controlled settings** — [A10](https://modal.com/apps/rl-exp/main/ap-WwBbIg7b6OSR5QMq5X6G36) and [L40S](https://modal.com/apps/rl-exp/main/ap-5NpsbTgKWrYRHlzoNMiKJV) used the same ordered prompt IDs, budgets, seeds, eager execution, 64 concurrent sequences, top-five scores and fixed cache. All 512 answers and token counts reconciled per batch. [L4](https://modal.com/apps/rl-exp/main/ap-f3yhniW9DUPU5IJIBtRWaO) was stopped while queued with no worker.

| GPU | Seconds for seeds 142, 242, 342 | Mean ± sample SD (n=3) | Combined tokens/s | Mean GPU active | Estimated US cents/batch |
|---|---|---:|---:|---:|---:|
| A10 | 19.23, 30.49, 23.48 | 24.40 ± 5.69 | 2,144 | 78.4% | 0.886 |
| L40S | 20.13, 22.66, 18.14 | 20.31 ± 2.26 | 2,583 | 63.7% | 1.302 |

**Explanation** — L40S saved 16.8% of batch time while costing 47% more per batch. Its lower sampled activity does not measure spare computational capacity. Keep A10 for rollout cost. L40S measured compute including startup is estimated at $0.089.

**Limitations** — Three panels in separate containers. Both arms had one length stop on seed 242. L40S logged a shutdown error after returning results. No billing data, training measurements or hardware-specific optimum established.

**Next experiment** — If further L40S tuning is warranted, test only 128 concurrent sequences at the original settings and check the 13.82 s threshold. Otherwise proceed to full-update profiling on A10.
