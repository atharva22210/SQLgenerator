# Plain pass@3 dataset pilot

We kept the original 96 training prompts and frozen 50M SFT model. Among
the 62 first-attempt failures, one plain retry rescued 13. The 49 remaining
failures received one new, unhinted sample from the same prompt and budget.
Every accepted answer passed execution, format, and length verification.
There were no model updates.

| Budget | Pass@1 | Pass@2 | Pass@3 | Third attempts |
|---|---:|---:|---:|---:|
| Zero | 10/24 | 14/24 | 15/24 | 10 |
| Low | 12/24 | 15/24 | 16/24 | 9 |
| Medium | 7/24 | 10/24 | 10/24 | 14 |
| High | 5/24 | 8/24 | 11/24 | 16 |
| Total | 34/96 | 47/96 | 52/96 | 49 |

The third attempt rescued 5/49 failures (10.2%) and increased total
coverage by 5.2 percentage points. Its gains came mostly from high in this
sample. Medium had no extra successes in 14 retries. These are pilot counts
and do not establish the rates for the larger corpus.

The [full collection](FixedForwardTakeaways.md) kept this rule.
Here pass@3 means the cumulative number with at least one accepted answer
in at most three attempts. Only first-time successes count as additions.

[Machine-readable counts](plain-pass3-summary.json) ·
[Modal run](https://modal.com/apps/ansh251/main/ap-YrdLGQKWsm80NDAcphQhgu)
