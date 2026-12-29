# 1B.1 · How much does returning five alternatives cost?

**Prediction** — Requesting only the sampled score should reduce processing time.

**Controlled settings** — [Modal trace](https://modal.com/apps/rl-exp/main/ap-zPOTIJnvSZDaFlPZmptH3t), [1A protocol](../1a_baseline/README.md). One eager A10 engine, 64 sequences. Clear prefix cache before each batch. Run both orders so each setting occurs once earlier and once later.

| Returned scores | Elapsed seconds | Generated tokens |
|---|---:|---:|
| Top five | 26.69 | 53,020 |
| Sampled | 20.25 | 53,025 |
| Sampled | 21.67 | 53,242 |
| Top five | 22.97 | 53,120 |

**Explanation** — Sampled-only averaged 20.96 s versus 24.83 s (15.6% less time). Every generated ID had a corresponding score. Warm-up took 45.20 s, while each cache reset took 1.5–2.1 ms. Use sampled-only for screening.

**Limitations** — Two timings per setting on one seeded panel, no independent seeds. Even the top-five repeats differed on 104 of 512 response fingerprints. The first full batch may pay additional initialization costs. The measurements cannot isolate CPU savings or demonstrate reward equivalence.

**Next experiment** — Allow graph execution at 64 sequences. Independently raise eager concurrency to test whether it shortens the batch.
