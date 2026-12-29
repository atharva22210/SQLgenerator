# 1B.5 · Is cache capacity limiting generation?

**Prediction** — [Fixed-cache screening](3_concurrency.md) showed about 18% usage at sampled times during 128-sequence decoding. More capacity seems unlikely to help.

**Controlled settings** — Same 128-sequence eager setup at 4,096 scheduled tokens. Replace the 4,096-block override with [automatic allocation at 50%](https://modal.com/apps/rl-exp/main/ap-YlY243MtdC3P8thSI2yYtO).

**Measured results** — Fixed took 20.02 and 18.31 s (19.16 s mean), peaking at 1.40 GiB sampled. Automatic took 23.91 and 16.37 s (20.14 s mean), peaking at 11.54 GiB.

**Explanation** — Automatic sizing reserved over 10 GiB extra. Its second observation was faster, but the average was slower. Prefer the smaller allocation to leave room for the future trainer.

**Limitations** — Two observations on one panel, different containers. Sampled memory is total device use. Long-context workloads may need more cache.

**Next experiment** — Skip conditional 1B.6 (70% and 90% allocations) and retest the combined settings on fresh panels.
