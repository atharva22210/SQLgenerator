# Off-policy forward KL with one shared teacher prompt pilot record

## Question

Can the 0.5B student learn the required budget, thinking, and SQL tags when
the 7B teacher gets one shared set of format instructions and the student
gets only the ordinary user message?

## Prediction

The shared prompt should make the teacher favor the correct opening. If the
student learns that preference, it should emit the format on held-out
questions without seeing the extra instructions or examples.

## Dataset and prompt changes

Qwen2.5-Coder-7B-Instruct originally generated reasoning followed by SQL.
Its generation prompt asked for brief, moderate, or detailed reasoning inside
`<think>` tags and a query inside `<sql>` tags. It asked Qwen to omit the
budget marker. After generation, the export measured the saved reasoning in
our 50M tokenizer, assigned the row to a budget, added the budget instruction
to the user prompt, and added the corresponding marker before the saved
answer. The original thinking and SQL blocks were preserved. Zero-budget
answers came from a separate SQL-only generation pass and were saved with
`<budget>zero</budget>` and a SQL block.

| Budget | Reasoning length used to assign training rows | Saved answer |
|---|---:|---|
| Zero | 0 | Budget marker and SQL |
| Low | 1–55 | Budget marker, thinking block, and SQL |
| Medium | 56–79 | Budget marker, thinking block, and SQL |
| High | 80–512 | Budget marker, thinking block, and SQL |

At evaluation, the nonzero budgets have a **maximum** of 55, 79, or 512
tokens, respectively. For example, medium can pass with fewer than 56
reasoning tokens if the thinking block is nonempty.
[Original generation prompt](../../../pretraining_experiments/qwen_sql_teacher/core.py#L81) ·
[Export verification](../../../pretraining_experiments/qwen_sql_teacher/export.py#L85)

### What we tried before the shared prompt

The first 2M-token off-policy run used fixed dataset answers and a teacher
instruction asking for the requested budget tag. Its student improved from
58.80% to 81.08% execution accuracy on the original zero/low/high panel.
Format adherence stayed at 0%. The dataset supplied the correct tag as
context for subsequent predictions. The live teacher distribution still
determined the target at each position. On 12 sampled training questions,
the teacher rarely predicted the start of the budget marker and consistently
gave more probability to starting a SQL block.
[Original screen and probability probe](Takeaways.md)

| Teacher prompt check | Zero | Low | Medium | High |
|---|---:|---:|---:|---:|
| Previous instruction | 0/4 | 0/4 | — | 0/4 |
| Explicit instruction and literal template | 0/4 | 0/4 | — | 0/4 |
| Earlier worked example | 0/4 | 4/4 | 4/4 | 4/4 |
| Budget-specific worked example | 4/4 | — | 4/4 | — |
| One shared instruction and two fixed examples | 4/4 | 4/4 | 4/4 | 4/4 |

Cells count answers that passed both format and length on the small training
probe. Dashes mark budgets omitted in that check. The earlier worked-example
row combines the initial check and the later medium follow-up. These probes
did not score SQL execution. We used the last prompt for the student pilot.
Every teacher prompt contained the same zero and low demonstrations, even
for medium and high. The student never saw the demonstrations. Neither
model generated fresh answers for training. Both scored the exported
dataset answers. [Earlier teacher checks and raw data](Takeaways.md#follow-up-teacher-prompt-check)

## Controlled settings

| Setting | Value |
|---|---|
| Student and teacher | Qwen2.5-Coder-0.5B-Instruct at `ea3f2471cf1b1f0db85067f1ef93848e38e88c25`, frozen Qwen2.5-Coder-7B-Instruct at `c03e6d358207e414f1eca0bb1891e29f1db0e242` |
| Teacher prompt | [One instruction and the same two examples](teacher_prompt.py) for every budget |
| Student prompt | Ordinary user message only during training and evaluation |
| Prefixes | Existing tagged dataset answers, with each model scoring the same amount of answer text |
| Training | Off-policy forward KL on assistant targets and EOS, temperature 1, 250K student input tokens |
| Training mix | Round robin by example across zero, low, medium and high SQL training pools, with no abstention for this format pilot |
| Optimizer | AdamW peak 0.00002, decay 0.01, 3% warmup, clip 1, batch target 8,192 tokens |
| Evaluation | 32 held-out questions asked under each of four budgets, 128 prompts per checkpoint |

## Measured results

The teacher met both format and length requirements on all 16 probe
generations, four per budget. The median probability of the first budget
token exceeded 99.96% in every budget. The probe was greedy on training
prompts and did not measure SQL execution.
[Common teacher raw probe](teacher-common-prompt-check.json) ·
[Modal probe](https://modal.com/apps/ansh251/main/ap-raEdb09t5xe0U0fXqi92t6)

The student trained for 250,058 input tokens in 31 updates. Evaluation
used the ordinary user message without the teacher instruction or examples.

| Budget | SQL correct before → after | Format before → after | Length before → after |
|---|---:|---:|---:|
| Zero | 14/32 → 26/32 | 0/32 → 32/32 | 32/32 → 32/32 |
| Low | 19/32 → 20/32 | 0/32 → 32/32 | 0/32 → 28/32 |
| Medium | 19/32 → 18/32 | 0/32 → 31/32 | 0/32 → 30/32 |
| High | 18/32 → 23/32 | 0/32 → 31/32 | 0/32 → 31/32 |

The single medium and high format failures both reached the generation cap.
Four low responses met the format but exceeded the length cap. Median
reasoning length was 0, 28, 32, and 38 tokens across the four budgets.
Combined SQL execution improved from 70/128 to 87/128. The 128 responses
come from 32 unique questions, so the aggregate is descriptive.

Training took 3 min 28 sec on one L40S and peaked at 24.68 GiB allocated.
The end-to-end comparison took 7 min 49 sec. Measured training and generation
time corresponds to about $0.15 at [Modal GPU list prices](https://modal.com/pricing),
before CPU, memory, and billing adjustments. The teacher probe was separate.
[Paired student results and timings](common-teacher-comparison.json) ·
[Modal student pilot](https://modal.com/apps/ansh251/main/ap-vlViMWI3VpNGIeARAGbKQn)

## Explanation

The extra context uses one zero-budget example and one low-budget example
on a separate schema. The same examples and instruction are used even when
the actual question requests medium or high. The matching response history
starts at different token indices for the student and teacher because their
chat prefixes have different lengths. The trainer selects each model's
assistant positions before comparing next-token probabilities.

## Limitations

The teacher check is small. The student pilot uses a new prompt and data
mixture, so the original 2M comparison cannot isolate the effect of the
teacher prompt. The 128 evaluation prompts measure transfer to held-out
SQL questions only. There is no abstention assessment in this pilot.

## Next experiment

Use the same ordinary student prompt and shared worked-example teacher
prompt in the [on-policy forward and reverse KL plan](../README.md#on-policy-forward-and-reverse-kl).
On-policy training replaces saved answer prefixes with fresh prefixes from
the current student. The successful 250K checkpoint already follows the
format on this pilot panel and is the proposed starting point for both
on-policy runs. A same-start fixed-answer continuation can isolate the effect
of changing prefix source.
