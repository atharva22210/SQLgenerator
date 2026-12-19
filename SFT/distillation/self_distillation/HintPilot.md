# Could feedback repair a failed SQL answer?

This collection pilot tested whether a hint could rescue first-attempt
failures. The subsequent [matched retry comparison](SQLFirstPilot.md)
reused the same failures to measure how much a second draw alone helped.

The frozen 50M SFT checkpoint sampled one answer each for 96 SQL training
prompts. There were 24 prompts in each budget and 96 distinct source
families. Each first failure received one hint-assisted retry at the
original budget. Format, thinking length, and execution result all had to
pass. The run made no model updates.

| Budget | First pass | Retried | Rescued | Accepted after both stages |
|---|---:|---:|---:|---:|
| Zero | 10/24 | 14 | 2 | 12/24 |
| Low | 12/24 | 12 | 1 | 13/24 |
| Medium | 7/24 | 17 | 0 | 7/24 |
| High | 5/24 | 19 | 2 | 7/24 |
| Total | 34/96 | 62 | 5 | 39/96 |

| Hint type | Attempts | Rescued |
|---|---:|---:|
| Wrong result, with the reference SQL supplied | 31 | 3 |
| SQL rejected or failed, with the error supplied | 28 | 1 |
| Correct SQL but failed format or length, with a format correction | 2 | 1 |
| No SQL extracted, with a request for a complete answer | 1 | 0 |

One retry rescued 5/62 failures, or 8.1%. Coverage increased from 35.4% to
40.6%. Of the 62 prompts retried, 61 first attempts passed format and 56
passed length. The corresponding retry counts were 51 and 43. The retry
matched the reference result on six prompts, but one low-budget answer used
76 thinking tokens and failed the 55-token cap. Seven of the 39 accepted
answers matched an empty or all-NULL fixture result, which is weaker evidence
than a match on informative rows.

The hints provided limited additional coverage under this exact retry
recipe. This pilot has no unhinted retry control, so the five rescues cannot
be attributed to the hint alone. The case counts for purely structural hints
are also too small to rank those hints. Compare the current repair prompt
against an unhinted second draw on the same failures before scaling. Keep
medium and high coverage visible, since both ended with only seven accepted
rows.

Across 158 generations, the run took 5 min 24 sec end to end and 2 min 47 sec
in A10 generation. The accepted response IDs, original prompts, and audit
rows are stored under
`/vol/sft/distillation/self_distillation/fixed-dataset-hint-pilot-v1/`.
[Summary data](hint-pilot-summary.json) ·
[Modal run](https://modal.com/apps/ansh251/main/ap-VuaI6Mtb1YN0X3Hqg35VBO)
