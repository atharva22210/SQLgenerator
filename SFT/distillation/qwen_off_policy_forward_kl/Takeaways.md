# Early Qwen forward KL experiment on three budget groups

This historical screen used 1,728 SQL prompts across zero, low and high.
For the four-budget study, start with the [full comparison](FullSeries.md).

## Question

Does continued training on a frozen Qwen 7B teacher's next-token probabilities
improve the Qwen Coder 0.5B student's held-out SQL execution, format, and
reasoning-budget adherence?

## Prediction

Direct next-token KL should avoid the specific format failure seen with GOLD.
We expect better format adherence and possibly better execution accuracy after
training. A decrease in training KL by itself cannot answer either question.

## Controlled settings

| Setting | Value |
|---|---|
| Starting student | Qwen2.5-Coder-0.5B-Instruct at `ea3f2471cf1b1f0db85067f1ef93848e38e88c25` |
| Frozen teacher | Qwen2.5-Coder-7B-Instruct at `c03e6d358207e414f1eca0bb1891e29f1db0e242` |
| Response prefixes | Fixed training responses with filtered high and zero/low replay |
| Sampler | Historical 85/15 high/old input-token mix measured in the native tokenizer. The run budget counts retokenized Qwen inputs. |
| Loss | Forward KL, temperature 1, assistant positions and EOS only |
| Tokens | 2M additional Qwen input tokens, stopping at a whole example |
| Optimizer | AdamW, peak LR 0.00002, weight decay 0.01, 3% warmup, cosine to 10% of peak, clip norm 1 |
| Batch and seed | 8,192 Qwen input tokens per update, seed 42 |
| Evaluation | Matched greedy generations on 2,328 held-out prompts and the shared MySQL judge |

The tokenizers match, but their LM heads have different amounts of padding.
The loss softmax uses only IDs defined by the tokenizer. Both models receive the same Qwen chat prompt. The system message asks for a
budget marker, a thinking block at nonzero budgets, and a final SQL block.
The user message names the specific budget, then gives the schema and
question. For example, the first low-budget prompt begins with
`Thinking budget: low (at most 55 reasoning tokens).` The zero and high
variants request no thinking block and at most 512 reasoning tokens,
respectively. The teacher scores each prefix of the existing trace. The
starting and trained students receive only the prompt during evaluation.

The reference trace determines the prefixes, and the teacher distribution
determines the target at each prefix. For example, forward KL rewards the
start of the budget tag to the extent that the teacher predicts it. The
saved tag itself would serve as a hard target only in a cross-entropy run.

## Measured results

| Pilot measurement | Result |
|---|---:|
| Training updates | 2 |
| Qwen input tokens | 16,590 |
| Measured update time | 8.41 seconds total |
| Training function time including initialization | 27.02 seconds |
| Peak allocated GPU memory | 24.30 GiB |
| First and second batch forward KL | 0.30253 and 0.29649 |
| Projected 2M update time at pilot throughput | 16.9 minutes |
| Projected 2M update GPU cost at list price | $0.56, plus CPU, memory and evaluation |

See [pilot data](pilot.json), the [pilot run](https://modal.com/apps/ansh251/main/ap-WS4yWIwBYDEFE58iZEJGoa),
and [Modal pricing](https://modal.com/pricing).

| SQL budget | Starting accuracy | Trained accuracy | Change | Format before and after | Length before and after |
|---|---:|---:|---:|---:|---:|
| Zero | 292 / 576 (50.69%) | 456 / 576 (79.17%) | +28.47 pp | 0% | 99.48% |
| Low | 365 / 576 (63.37%) | 459 / 576 (79.69%) | +16.32 pp | 0% | 0% |
| High | 359 / 576 (62.33%) | 486 / 576 (84.38%) | +22.05 pp | 0% | 0% |
| All SQL | 1,016 / 1,728 (58.80%) | 1,401 / 1,728 (81.08%) | +22.28 pp | 0% | — |

Across the SQL panel, 458 outputs changed from wrong to correct and 73 changed
from correct to wrong. Both abstention groups scored 0% on the format-dependent
proxy before and after. A separate lexical detector found missing-context
responses after training on 265 of 300 zero-budget and 251 of 300 low-budget
abstention prompts. It also flagged 19 of 576 answerable zero-budget prompts
after training. These are detector counts, not a human assessment.

| Resource or training measurement | Observed |
|---|---:|
| Student input tokens / optimizer updates | 2,000,016 / 240 |
| Mean forward KL over first / last 10 updates | 0.2321 / 0.0940 |
| Updates above the gradient clip threshold before clipping | 240 / 240 |
| Peak allocated GPU memory | 25.02 GiB |
| Training function time, including load and saves | 17 min 51 sec |
| Starting / trained generation on L4 | 3 min 20 sec / 2 min 21 sec |
| Starting / trained judging wall time | 58 sec / 41 sec |
| Full comparison wall time | 26 min 11 sec |
| Estimated training GPU charge | $0.59 |
| Estimated training and evaluation GPU charge | $0.66 |

The charge estimates multiply measured function runtimes by published GPU
rates. They exclude CPU, RAM, storage, the separate pilot and format probe,
credits, and any billing differences. See [paired metrics and timings](comparison.json),
[training history](train-summary.json), [the full screen](https://modal.com/apps/ansh251/main/ap-BjkyLx8c4HoFMyzs1E5lTd),
and [Modal pricing](https://modal.com/pricing).

## Explanation

Training improved execution without teaching the required format. All 256
answers in the first post-training shard lacked the budget and thinking tags.
For the restorative justice example, the trained checkpoint generated a SQL
block that grouped and counted by year. It omitted both the budget line and
the low-budget reasoning block.

We scored the exact opening token paths on 12 training prompts, four each
from zero, low, and high. The frozen teacher gave the direct SQL opening
higher probability on every prompt.

| Model | Median probability of the first budget-tag token | Median probability of the complete `<sql>` opening |
|---|---:|---:|
| Qwen 7B teacher | 0.0185% | 43.05% |
| Starting Qwen 0.5B student | 0.1551% | 2.83% |
| Trained Qwen 0.5B student | 0.0050% | 36.19% |

The two columns measure different spans. The complete budget-tag path also
scored below the complete SQL opener on every probe. Forward KL lowered the
student's preference for the required opening on these examples while it
learned the teacher's SQL behavior. The original reasoning trace generator
explicitly requested no budget tag. The export added it later. The current
training prompt asks for that tag, but the probability probe shows that the
frozen teacher rarely predicted its first token. The saved reference is
present as context for subsequent predictions and never serves as a hard
token label in this run.
[Probe data](format-probe.json) · [Probe run](https://modal.com/apps/ansh251/main/ap-xq7KfD4tKTDBNvf35XopBS) ·
[Original generation prompt](../../../pretraining_experiments/qwen_sql_teacher/core.py) ·
[Budget marker insertion](../../../pretraining_experiments/qwen_sql_teacher/export.py)

## Limitations

The screen uses one seed and compares against the starting checkpoint. A
matched cross-entropy continuation is needed to identify an advantage over
further training. The 12-prompt probe covers the opening token paths only,
so it does not establish which reasoning or SQL tokens explain the accuracy
gain.

## Next experiment

This early run improved SQL execution but never learned the required tags.
The teacher checks below led to a [shared instruction pilot](SharedTeacherPilot.md).
The later [full series](FullSeries.md) also changed the sampler and evaluation
panel. Its percentages cannot be compared directly with this earlier screen.

## Follow-up teacher prompt check

We tested whether a format instruction supplied only to the teacher could
produce better targets while preserving the student's original prompt. All
three variants used the same 12 training questions, with four each for zero,
low, and high, and greedy decoding. The literal-template variant specified
the exact budget tag and included a placeholder response. The worked-example
variant used the original system instruction and showed a separate example
that counted paid orders, with the correct budget tag and response structure
for the requested budget. The example used a different schema from the
question being answered.

| Teacher prompt | Zero format and length | Low format and length | High format and length |
|---|---:|---:|---:|
| Previous instruction | 0 / 4 | 0 / 4 | 0 / 4 |
| Explicit instruction and literal template | 0 / 4 | 0 / 4 | 0 / 4 |
| Previous instruction plus a worked example | 0 / 4 | 4 / 4 | 4 / 4 |

With the worked example, the median first-token probability for the budget tag
was 93.02% on low and 97.79% on high, up from about 0.02% with the previous
instruction. For zero it was 7.86%, and all four answers still omitted the
budget marker. The teacher generated appropriate reasoning blocks on all
eight nonzero prompts with the worked example. This is a format and length
check only. It does not measure SQL execution or establish that a student
can learn the format without the example. The two probe functions took 62
seconds of L40S time in total, about $0.03 at the published GPU rate.

[Instruction results](teacher-instruction-check.json) ·
[Worked-example results](teacher-worked-example-check.json) ·
[Instruction run](https://modal.com/apps/ansh251/main/ap-EzX8bPrJwjQp3jBxonf9cB) ·
[Worked-example run](https://modal.com/apps/ansh251/main/ap-ahhoVZck1XJ9TXjYmEQOBS)

### Zero and medium follow-up

Medium examples were available in the published training pool. The completed
0.5B comparison used high data with zero and low replay, so it did not train
on medium or measure medium. This follow-up added four medium SQL training
prompts selected by stable example-ID hash and reused the four zero prompts.
Both variants showed one worked example. The budget-specific zero prompt
added the literal opening line and the instruction “The zero budget omits
reasoning only. Include the budget line even when there is no thinking block.”
The budget-specific medium prompt named the literal medium marker and the
79-token thinking limit.

| Prompt | Zero passes format and length | Medium passes format and length |
|---|---:|---:|
| Earlier worked example | 0 / 4 | 4 / 4 |
| Budget-specific worked example | 4 / 4 | 4 / 4 |

The median first-token probability of the zero budget marker rose from 7.86%
to 97.28%. All four successful zero answers had a zero budget marker, no
thinking block, and a SQL block. All four medium answers had the medium
marker, a thinking block within 79 tokens, and a SQL block. These are teacher
format checks on training prompts. No SQL execution or student transfer was
measured. The probe used 29 seconds of L40S function time.
[Raw results](teacher-zero-medium-check.json) ·
[Modal run](https://modal.com/apps/ansh251/main/ap-2yHbUc9SE9jB0dzAQBy2e2)
