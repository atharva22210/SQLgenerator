# 1B.2 · Do CUDA graphs shorten a complete batch?

**Prediction** — Less launch overhead may help this small model.

**Controlled settings** — [Graph run](https://modal.com/apps/rl-exp/main/ap-xbd8NnUVrOpHpIZWqhkBJL) versus [sampled-only eager timings](1_scores.md), 64 sequences and otherwise the same panel and cache. vLLM captured 19 piecewise graph shapes.

**Measured results** — Graph mode took 24.11 and 19.36 s versus 20.25 and 21.67 s eager. Initialization rose from 24.83 to 43.82 s. Warm-up remained about 45 s.

**Explanation** — No clear average gain. The second graph batch was faster than either eager observation. Keep eager for the initial sweep given the extra startup.

**Limitations** — The first graph batch was the first full workload on its engine. Both eager observations followed a full top-five batch. Retest after a full-sized warm-up before ruling out graphs.

**Next experiment** — Compare eager concurrency at fixed token budget.
