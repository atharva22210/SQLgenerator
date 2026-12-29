# 1A · One A10 rollout batch

**Question** — Does continuous batching keep the GPU busy through the last answer?

**Prediction** — With enough requests waiting, short answers should be replaced quickly. A few long answers may dominate the end of the update.

**Controlled settings** — [Protocol](README.md) · [Modal run](https://modal.com/apps/rl-exp/main/ap-vUJ5ZBD6r0CsqFXZW1Cs5P) · 29 Dec 2026. SFT-1 BF16, FlexAttention, eager vLLM, 64 sequences, 4,096 scheduled tokens, 4,096 cache blocks of 16 tokens, memory fraction 0.5, prefix caching on. Temperature 1, unrestricted sampling, top-five log probabilities, EOS 0 or 1,536 tokens within context. K=8.

**Measured results** — Initialization took 24.63 s and warm-up plus cache reset took 45.33 s. The measured batch took 20.98 s for 53,136 tokens (2,533/s) and 512 answers (24.41/s). All stopped normally. Mean lengths by increasing budget were 50.9, 94.5, 128.0 and 141.7 tokens. Maximum length was 427. Across 105 GPU samples, utilization averaged 49.9% and peak sampled memory was 1.37 GiB.

| Completed | 50% | 90% | 95% | 99% | 511 of 512 | 100% |
|---|---:|---:|---:|---:|---:|---:|
| Seconds | 8.92 | 15.15 | 15.88 | 16.72 | 17.23 | 20.98 |

**Explanation** — The waiting queue drained at 14.59 s. The last five answers accounted for 20.3% of elapsed time after the 99% mark. The final answer ran alone for 3.75 s. This supports the tail prediction even without length-limit stops.

**Limitations** — One panel, one seed. Tail duration is not all recoverable. The trace does not link finish times to budgets. Instrumentation overhead was not isolated. A missing monitoring dependency stopped the first launch. The successful retry logged an engine shutdown error after results returned. All 923 event records reconciled with the returned token and answer counts. At the four-core planning rate the 90.93 s inside the successful function cost about $0.033, excluding external startup, teardown and failed launch. This is not a billing statement.

**Next experiment** — Hold the manifest fixed and test sampled-token log probabilities alone against top five. Compare complete batch seconds, tokens/s and tail share. Later test high-budget-first submission across panels because the last answer can materially affect the ranking.
