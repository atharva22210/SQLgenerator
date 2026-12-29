# 1B.8 · Does submitting high-budget questions first shorten the tail?

**Prediction** — Earlier admission might help longer answers finish before other work runs out.

**Controlled settings** — Same [finalist runs and source links](7_finalists.md). Sort by descending budget while preserving within-budget order and per-question seeds. The [protocol](README.md) alternates which order runs first. Columns list seeds 142, 242 and 342. Summary is mean ± sample SD across three panels.

| Mode and order | Batch seconds | Mean seconds | Last five seconds | Mean last five | Generated tokens | Length stops |
|---|---|---|---|---|---|---|
| Eager shuffled | 22.68, 34.16, 23.90 | 26.91 ± 6.31 | 0.49, 11.52, 1.70 | 4.57 ± 6.05 | 49819, 54177, 53822 | 0, 1, 0 |
| Eager high first | 19.48, 31.97, 31.99 | 27.81 ± 7.22 | 1.90, 10.63, 10.59 | 7.71 ± 5.03 | 50252, 54270, 54934 | 0, 1, 1 |
| Graph shuffled | 17.73, 34.46, 23.38 | 25.19 ± 8.51 | 0.59, 12.16, 1.72 | 4.82 ± 6.37 | 49700, 54032, 53526 | 0, 1, 0 |
| Graph high first | 19.67, 32.99, 21.57 | 24.74 ± 7.20 | 2.24, 11.86, 0.84 | 4.98 ± 6.00 | 50220, 54163, 53457 | 0, 1, 0 |

**Explanation** — High-first saved 0.45 s on average with graphs and cost 0.90 s eager. Neither mode saw a lower mean tail. Retain shuffled submission.

**Limitations** — Output lengths changed with scheduling despite fixed seeds. One additional length stop affected the eager result on panel 342. We cannot isolate scheduling from generation variation or infer significance.

**Next experiment** — Compare GPU prices using the same shuffled panels and report startup and warm costs separately.
