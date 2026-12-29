# Does higher concurrency make L40S cheaper than A10?

**Prediction** — More active sequences might improve L40S throughput. Matching A10 requires a mean below 13.82 s per 512 answers.

**Controlled settings** — [Modal run](https://modal.com/apps/rl-exp/main/ap-3h4RQGS6uAoacLNEmvI0Ik) and [64-sequence controls](Takeaways.md). Only the cap changed. All three ordered prompt sets matched and reached 128 active sequences. Exclude seed 42 from both comparisons.

| L40S cap | Seed 142 s | Seed 242 s | Seed 342 s | Mean ± sample SD (n=3) | Combined tokens/s | US cents/batch |
|---|---:|---:|---:|---:|---:|---:|
| 64 | 20.13 | 22.66 | 18.14 | 20.31 ± 2.26 | 2,583 | 1.302 |
| 128 | 17.47 | 26.11 | 17.55 | 20.38 ± 4.97 | 2,575 | 1.306 |

**Explanation** — Time lost on seed 242 offset both improvements. Mean GPU activity fell from 63.7% to 58.7%. The follow-up cost an estimated $0.088 including measured startup.

**Limitations** — Three panels in separate containers. Both runs hit the length cap once on 242. The 0.07 s mean difference is too small to establish a reliable speed difference.

**Next experiment** — Retain A10 at 64 for full RL profiling. Measure cost per complete update.
