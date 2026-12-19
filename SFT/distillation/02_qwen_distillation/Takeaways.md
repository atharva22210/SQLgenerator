# What a 7B teacher taught the 0.5B Qwen student

[All experiments](../README.md) · [Plots](plots/) · [Results](results/)

<a id="fullseries"></a>

The 0.5B Qwen student learned from a frozen 7B Qwen teacher. Both use
the same token IDs, so their next-token probabilities can be compared
directly. First we trained the student on saved answers. We then copied
that checkpoint into two independent runs to test the direction of KL.

**What changed?** The original model solved 2,111 of 3,061 questions.
The first stage raised that to 2,563. Both continuations reached 2,673.
The tie hides different results by reasoning budget.

![Greedy SQL accuracy by Qwen checkpoint and budget](plots/execution.png)

The main bar combines low, medium and high according to their question
counts. Zero uses a separate panel. SQL can be extracted from an answer
that lacks the requested tags, so a model can execute correct SQL while
failing the format check.

## How one answer reaches the loss

The student receives a question, a schema and a reasoning budget. The
teacher also receives formatting instructions and two worked examples.
The teacher stays frozen. At each step both models score the same answer
tokens so far, even if the student has made a mistake. The extra teacher
context shifts their absolute positions. We align them by answer position.

For example, if the student has already opened a SQL block, the teacher
scores the next token inside that block. It cannot go back and insert
a missing reasoning block. The student gets a chance to learn that earlier
choice when both models score the prefix just before the opening tag.

## Checkpoint lineage

The frozen teacher was Qwen2.5-Coder-7B-Instruct at revision
`c03e6d358207e414f1eca0bb1891e29f1db0e242`.

| Stage | Starting student | Answer prefixes | Loss |
|---|---|---|---|
| Off-policy forward KL | Original Qwen2.5-Coder-0.5B-Instruct | Fixed saved SQL answers | Forward KL |
| On-policy forward KL | Completed 2M off-policy checkpoint | Fresh answers from the current student | Forward KL |
| On-policy reverse KL | Same completed 2M off-policy checkpoint | Fresh answers from the current student | Reverse KL |

The sampler cycled through all four SQL budgets. The 7B teacher is
frozen and gets the [same shared format prompt](qwen_off_policy_forward_kl/teacher_prompt.py) as the
pilots. The student gets the ordinary user prompt throughout. The two
on-policy runs are independent and use the same sampling settings. Comparing
either on-policy result with the original baseline shows the combined two
training stages. An equal-budget off-policy continuation from the same
initializer would isolate the effect of changing the source of prefixes.

## What the optimizer saw

![Training KL for the three full stages](plots/training-loss.png)

Each panel starts its token counter at zero. Each thin line shows 242
updates. The darker line averages the latest ten. Read each vertical scale
separately. Fixed prefixes come from saved answers. Fresh prefixes include
the student’s own errors and change as training proceeds.

- On fixed answers, forward KL fell from 0.4280 to 0.0798 nats per answer
  token, comparing the first and last ten updates.
- With fresh answers, forward KL went from 0.2547 to 0.1334. The teacher
  weights the possible next tokens in this loss.
- Reverse KL went from 0.1922 to 0.1187. Here the student weights those
  possibilities. Its smaller final value cannot establish superior accuracy.

Both directions use the same already-written student tokens. Choosing
who generates the prefix and choosing the KL direction are separate decisions.
The two fresh-answer runs used about 72 and 59 minutes respectively just
for generation. [History sources](../README.md#rebuild-plots) · [Timing comparison](#fullreversetakeaways)

## Full evaluation

We used the archived SFT prompt and fixture files in
`/vol/sft/evaluations/qwen-c200-zero-8m-val-576-v2`. The main SQL set comprises
1,343 low, 973 medium, and 745 high prompts, for 3,061 total. The 576 paired
zero-budget prompts are reported separately. We kept each archived
prompt, reference SQL, fixture and reasoning cap fixed across checkpoints.
The same greedy decoder settings and MySQL judge produced the results below.

## Interpretation

Fresh forward KL solved 45 more high-budget queries than its starting
checkpoint. Reverse KL solved 18 fewer high-budget queries than fresh
forward KL, but made up the difference with six more low and twelve more
medium matches. Neither direction won overall. The two continuations share
a starting point and budget. Comparing either with the earlier checkpoint
also changes total training time.

## Full results and sources

All three full 2M runs and their evaluations have completed. The original
student baseline also completed on the same prompts and fixtures.

- [Full forward-KL takeaways](#fullforwardtakeaways)
- [Full reverse-KL takeaway and three-way comparison](#fullreversetakeaways)
- [Full results, checkpoint paths, and timings](results/full-series-results.json)
- [Modal run](https://modal.com/apps/ansh251/main/ap-ODzO5616CSyV1jCz9aemIf)

The subsequent [50M experiments](../03_off_policy_self_distillation/Takeaways.md#readme) used a separate model and training recipe.

## Supporting records

Expand a record for its exact settings, evidence and follow-up.

<a id="fullforwardtakeaways"></a>

<details>
<summary>Fixed and fresh forward KL · settings and full scores</summary>

### Question

How well do the two full forward-KL checkpoints answer the original
3,061 held-out SQL queries, and do they retain the requested response format
and thinking-length limits?

### Prediction

The shared format prompt should preserve the format transfer observed in
the earlier development checks. Fresh student prefixes may improve
execution and budget adherence after the off-policy stage. The experiment
measures the effect of adding that stage to the completed off-policy model.

### Controlled settings

Both stages use pinned Qwen Coder 0.5B Instruct, the same frozen Qwen Coder
7B teacher, and the same shared teacher-only instruction and examples. The
student receives the ordinary user prompt. Off-policy forward KL starts
from the original student and scores saved answer prefixes. On-policy
forward KL starts from the completed off-policy checkpoint and scores
fresh student prefixes. Each stage uses 2M additional student input tokens
and all four training budgets. See the [full run record](#fullseries).

All scores below use the original frozen SFT fixtures and prompts,
greedy decoding, and the shared MySQL judge. The original 576 zero-budget
queries are evaluated separately.

### Measured results

| Budget | Original student SQL | Off-policy forward KL SQL | On-policy forward KL SQL |
|---|---:|---:|---:|
| Low | 1,020/1,343 (75.95%) | 1,192/1,343 (88.76%) | 1,223/1,343 (91.06%) |
| Medium | 651/973 (66.91%) | 790/973 (81.19%) | 824/973 (84.69%) |
| High | 440/745 (59.06%) | 581/745 (77.99%) | 626/745 (84.03%) |
| Main panel | 2,111/3,061 (68.96%) | 2,563/3,061 (83.73%) | 2,673/3,061 (87.32%) |
| Zero, separate subset | 197/576 (34.20%) | 491/576 (85.24%) | 495/576 (85.94%) |

| Setting | Original format / length | Off-policy format / length | On-policy format / length |
|---|---:|---:|---:|
| Main panel | 0/3,061 / 0/3,061 | 3,053/3,061 / 3,052/3,061 | 3,049/3,061 / 3,049/3,061 |
| Zero | 0/576 / 574/576 | 575/576 / 575/576 | 575/576 / 575/576 |

The full result file preserves format and length counts for every budget.
Median reasoning length after off-policy vs. on-policy training was
16 vs. 14 tokens for low, 23 vs. 19 for medium, and 47 vs. 27 for high.

| Training | Student input tokens | Updates | Training time | Peak allocated GPU memory |
|---|---:|---:|---:|---:|
| Off-policy forward KL | 2,000,164 | 242 | 27 min 02 sec | 24.68 GiB |
| On-policy forward KL | 2,000,122 | 242 | 1 hr 41 min 35 sec | 24.75 GiB |

On-policy rollout generation took 1 hr 12 min 12 sec of the training time.
[Full metrics and timings](results/full-forward-results.json) ·
[Original baseline](results/full-original-baseline.json) ·
[Full forward evaluations](https://modal.com/apps/ansh251/main/ap-3ualLuvyV96t8vYvORzLrk)

![Full Qwen training curves including the parallel reverse-KL comparison](plots/training-loss.png)

The first two panels correspond to this report. The third starts from
the same off-policy weights as the second. Each panel has a separate
loss scale. [How to read these curves](#fullseries)

### Explanation

The off-policy model gained 452 correct queries over the original student
on the main set. Continuing with on-policy forward KL added a net 110
correct queries, including 45 on high-budget requests. Format and length
remained above 99.6% on the main set. The on-policy checkpoint used shorter
median reasoning in each nonzero budget.

### Limitations

The two stages are sequential. The on-policy checkpoint has twice the
additional student input tokens of the off-policy checkpoint. An
equal-budget off-policy continuation from the same initializer would be
needed to isolate the effect of using student-generated prefixes. One
training seed and one fixture set limit generalization claims.

### Next experiment

The [reverse KL comparison](#fullreversetakeaways) tied forward KL at 2,673 matches. A second fixed-answer stage would help isolate the effect of fresh prefixes.

</details>

<a id="fullreversetakeaways"></a>

<details>
<summary>Reverse KL · matched comparison and timings</summary>

### Question

Does reversing the KL direction improve SQL execution, format, or length
adherence when both on-policy runs start from the same full off-policy
checkpoint?

### Prediction

Reverse KL could concentrate probability on fewer teacher-supported answers.
Whether that helps across the original evaluation budgets is a measured
question. On-policy generation is expected to dominate run time in both
directions.

### Controlled settings

Both on-policy runs start from the completed 2M-token shared-teacher
off-policy checkpoint. They use the same Qwen Coder 0.5B student, frozen Qwen
Coder 7B teacher, shared teacher-only format prompt, round-robin SQL
budget order, and rollout settings. Each processes 2M additional student
input tokens. The reporting baseline is the original Qwen Coder 0.5B Instruct
checkpoint. Prompt and fixture fingerprints match for all four evaluations.
[Full run settings](#fullseries)

### Measured results

| SQL budget | Original student | Off-policy forward KL | On-policy forward KL | On-policy reverse KL |
|---|---:|---:|---:|---:|
| Low | 1,020/1,343 | 1,192/1,343 | 1,223/1,343 | 1,229/1,343 |
| Medium | 651/973 | 790/973 | 824/973 | 836/973 |
| High | 440/745 | 581/745 | 626/745 | 608/745 |
| Main panel | 2,111/3,061 | 2,563/3,061 | 2,673/3,061 | 2,673/3,061 |
| Zero, separate subset | 197/576 | 491/576 | 495/576 | 494/576 |

| Panel and metric | Original student | Off-policy forward KL | On-policy forward KL | On-policy reverse KL |
|---|---:|---:|---:|---:|
| Main format | 0/3,061 | 3,053/3,061 | 3,049/3,061 | 3,054/3,061 |
| Main length | 0/3,061 | 3,052/3,061 | 3,049/3,061 | 3,054/3,061 |
| Zero format | 0/576 | 575/576 | 575/576 | 576/576 |
| Zero length | 574/576 | 575/576 | 575/576 | 576/576 |

Reverse KL processed 2,000,150 student input tokens in 242 updates on one
L40S. Training took 1 hr 29 min 50 sec, including 59 min 19 sec of rollout
generation. Peak allocated GPU memory was 24.75 GiB. Full greedy generation
on the L4 took 2 min 57 sec. Forward KL took 1 hr 41 min 35 sec to train,
including 1 hr 12 min 12 sec of rollout generation.
[Full metrics and timings](results/full-series-results.json)

![Qwen execution accuracy across the full series](plots/execution.png)

Read the green and orange bars as a matched comparison. The blue bar
is their shared starting point. [Training histories](#fullseries)

### Explanation

On the main panel the two on-policy checkpoints tied at 87.32% SQL execution.
Reverse KL gained six correct results at low and 12 at medium relative to
forward KL, and lost 18 at high. Reverse KL met format and length on five
more main-panel outputs and one more zero output. Its shorter runtime
coincided with less time spent generating fresh answers.

### Limitations

The equal overall counts do not imply that the checkpoints answered the
same questions correctly. The pilot rankings did not reproduce on the full
main panel. This is a one-seed comparison on the established fixture set.
A same-start fixed-prefix continuation would be needed to isolate the
effect of adding on-policy training versus adding more training.

### Follow-up and open question

The tie leaves open whether either direction has a stable advantage by
budget. A matched repeat across seeds would test that. The subsequent
[50M self-training study](../03_off_policy_self_distillation/Takeaways.md#readme) starts from
a different student and answers a separate question.

</details>

<a id="sharedteacherpilot"></a>

<details>
<summary>Pilot · learning the answer format</summary>

### Question

Can the 0.5B student learn the required budget, thinking, and SQL tags when
the 7B teacher gets one shared set of format instructions and the student
gets only the ordinary user message?

### Prediction

The shared prompt should make the teacher favor the correct opening. If the
student learns that preference, it should emit the format on held-out
questions without seeing the extra instructions or examples.

### Dataset and prompt changes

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

#### What we tried before the shared prompt

The first 2M-token off-policy run used fixed dataset answers and a teacher
instruction asking for the requested budget tag. Its student improved from
58.80% to 81.08% execution accuracy on the original zero/low/high panel.
Format adherence stayed at 0%. The dataset supplied the correct tag as
context for subsequent predictions. The live teacher distribution still
determined the target at each position. On 12 sampled training questions,
the teacher rarely predicted the start of the budget marker and consistently
gave more probability to starting a SQL block.
[Original screen and probability probe](#takeaways)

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
dataset answers. [Earlier teacher checks and raw data](#follow-up-teacher-prompt-check)

### Controlled settings

| Setting | Value |
|---|---|
| Student and teacher | Qwen2.5-Coder-0.5B-Instruct at `ea3f2471cf1b1f0db85067f1ef93848e38e88c25`, frozen Qwen2.5-Coder-7B-Instruct at `c03e6d358207e414f1eca0bb1891e29f1db0e242` |
| Teacher prompt | [One instruction and the same two examples](qwen_off_policy_forward_kl/teacher_prompt.py) for every budget |
| Student prompt | Ordinary user message only during training and evaluation |
| Prefixes | Existing tagged dataset answers, with each model scoring the same amount of answer text |
| Training | Off-policy forward KL on assistant targets and EOS, temperature 1, 250K student input tokens |
| Training mix | Round robin by example across zero, low, medium and high SQL training pools, with no abstention for this format pilot |
| Optimizer | AdamW peak 0.00002, decay 0.01, 3% warmup, clip 1, batch target 8,192 tokens |
| Evaluation | 32 held-out questions asked under each of four budgets, 128 prompts per checkpoint |

### Measured results

The teacher met both format and length requirements on all 16 probe
generations, four per budget. The median probability of the first budget
token exceeded 99.96% in every budget. The probe was greedy on training
prompts and did not measure SQL execution.
[Common teacher raw probe](results/teacher-common-prompt-check.json) ·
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
[Paired student results and timings](results/common-teacher-comparison.json) ·
[Modal student pilot](https://modal.com/apps/ansh251/main/ap-vlViMWI3VpNGIeARAGbKQn)

### Explanation

The extra context uses one zero-budget example and one low-budget example
on a separate schema. The same examples and instruction are used even when
the actual question requests medium or high. The matching response history
starts at different token indices for the student and teacher because their
chat prefixes have different lengths. The trainer selects each model's
assistant positions before comparing next-token probabilities.

### Limitations

The teacher check is small. The student pilot uses a new prompt and data
mixture, so the original 2M comparison cannot isolate the effect of the
teacher prompt. The 128 evaluation prompts measure transfer to held-out
SQL questions only. There is no abstention assessment in this pilot.

### Follow-up and open question

The [forward](#forwardpilot) and
[reverse](#reversepilot) pilots both continued from
this 250K checkpoint. The [full series](#fullseries) trained a new 2M
starting checkpoint. A second fixed-answer stage would help separate the
effect of fresh prefixes from additional training.

</details>

<a id="forwardpilot"></a>

<details>
<summary>Pilot · fresh prefixes with forward KL</summary>

### Question

Does continuing from the format-trained Qwen Coder 0.5B checkpoint with
student-generated prefixes improve SQL execution or reasoning length while
preserving the response format?

### Prediction

The frozen 7B teacher should give feedback at prefixes that the student
actually encounters. We expect high format adherence to carry over from the
starting checkpoint. SQL execution and length adherence may improve, but
the existing student already did well on the small held-out panel.

### Controlled settings

| Setting | Value |
|---|---|
| Starting checkpoint | `qwen-common-teacher-250k-v1`, the completed [off-policy format pilot](#sharedteacherpilot) |
| Frozen teacher | Qwen2.5-Coder-7B-Instruct, revision `c03e6d358207e414f1eca0bb1891e29f1db0e242` |
| Student prompt | Ordinary budget, schema, and question, with no examples |
| Teacher prompt | [Same shared instruction and examples](qwen_off_policy_forward_kl/teacher_prompt.py), followed by the student's user prompt |
| Training data | Round robin by example across zero, low, medium and high SQL prompts. Only prompts are read from the training rows. |
| Fresh answers | Current student, one sample per prompt, temperature 1, no top-k or top-p restriction, up to 512 new tokens |
| Training loss | Next-token forward KL at student-generated answer positions, with the teacher frozen |
| Training budget | 250K additional student input tokens, batch target 8,192, AdamW peak LR 0.00002, decay 0.01, gradient clip 1, seed 42 |
| Evaluation | Same 128 greedy prompts as the off-policy pilot, 32 held-out questions at each of the four budgets |

The student collects all rollouts for an optimizer update before the weights
change. It samples fresh responses after the update. The teacher scores
those exact tokens. Malformed generations remain in training. A sampled EOS
is scored and a capped rollout does not get an invented EOS. The starting
checkpoint's existing evaluation is reused on the matching panel.

### Measured results

The run completed 250,009 additional input tokens in 31 updates. The reporting
baseline is the original Qwen2.5-Coder-0.5B-Instruct checkpoint. It was measured
on the same 128 prompts with the same ordinary student prompt and MySQL judge.
[Original student baseline](results/common-teacher-comparison.json)

| Budget | SQL correct baseline → on-policy | Format baseline → on-policy | Length baseline → on-policy |
|---|---:|---:|---:|
| Zero | 14/32 → 25/32 | 0/32 → 32/32 | 32/32 → 32/32 |
| Low | 19/32 → 23/32 | 0/32 → 32/32 | 0/32 → 32/32 |
| Medium | 19/32 → 22/32 | 0/32 → 32/32 | 0/32 → 32/32 |
| High | 18/32 → 23/32 | 0/32 → 32/32 | 0/32 → 32/32 |
| All prompts | 70/128 → 93/128 | 0/128 → 128/128 | 32/128 → 128/128 |

This table measures the combined change from the original student through
off-policy training and then on-policy forward KL. The raw paired run retains
the off-policy initializer's scores so the training sequence can be audited.
Median reasoning lengths after on-policy forward KL were 0, 19, 21, and 22
tokens for zero, low, medium, and high. Length adherence measures compliance
with an upper limit and requires a nonempty thinking block for nonzero budgets.

| Training rollouts | Sampled | Passed format | Passed length | Hit 512-token cap |
|---|---:|---:|---:|---:|
| Zero | 370 | 348 | 363 | 4 |
| Low | 370 | 346 | 351 | 3 |
| Medium | 370 | 335 | 343 | 9 |
| High | 370 | 334 | 349 | 10 |

Training took 13 min 15 sec on one L40S. Sampling consumed 9 min 33 sec of
that time. Training peaked at 24.67 GiB. The run took 15 min 51 sec end to
end with the existing starting scores reused. Measured training and new
evaluation GPU time corresponds to about $0.46 at [Modal list prices](https://modal.com/pricing),
excluding CPU, memory, and billing adjustments.
[Paired scores](results/forward-comparison.json) · [Training history](results/forward-train-summary.json) ·
[Modal run](https://modal.com/apps/ansh251/main/ap-t0mV9FmMkXjaDUnAw6X16o)

### Explanation

The starting checkpoint already learned the format using fixed dataset
prefixes. This run changes the source of answer prefixes and continues
training. During rollouts, the format is requested by the ordinary budget
prompt and produced by the student without demonstrations. During scoring,
the teacher sees its fixed format examples plus the student's actual answer
history. It provides a probability distribution at each position.

### Limitations

The headline comparison folds together both training stages. A same-start,
equal-budget fixed-prefix continuation is still needed to isolate any benefit
of on-policy prefixes. The current pilot evaluates SQL only and uses one seed and 32 distinct
held-out questions. The user approved keeping this pilot check and requested
the existing 3,061-query SFT evaluation for the three checkpoints once all
are ready. The pilot is an early check, and the original evaluation is
required for the full comparison.

### Follow-up and open question

The [full comparison](#fullreversetakeaways) used a fresh 2M
off-policy initializer for both directions. It evaluated 3,061 main
questions and 576 separate zero-budget prompts. The 128 prompts here
were a development check. Repeating the full comparison across seeds
would test whether the observed budget differences persist.

</details>

<a id="reversepilot"></a>

<details>
<summary>Pilot · fresh prefixes with reverse KL</summary>

### Question

With the same Qwen Coder student, teacher, and on-policy rollout procedure,
how does reversing the KL direction affect SQL execution, format, and
reasoning-length adherence?

### Prediction

Reverse KL puts more weight on tokens that the student already considers
likely and penalizes those the teacher considers unlikely. It could
concentrate the student on a narrower set of teacher-supported answers.
Whether that helps SQL accuracy or preserves format is a measured question.
Training loss values from forward and reverse KL are different objectives.

### Controlled settings

The run starts from `qwen-common-teacher-250k-v1`, the same format-trained
student as the [forward-KL pilot](#forwardpilot). Its settings match
the forward-KL run except for the KL direction. The reporting baseline is
the original Qwen2.5-Coder-0.5B-Instruct model.

| Setting | Value |
|---|---|
| Teacher | Frozen Qwen2.5-Coder-7B-Instruct with the [shared format instruction and examples](qwen_off_policy_forward_kl/teacher_prompt.py) |
| Student input | Question, schema, and requested budget |
| Rollouts | Fresh student answers, sampled at temperature 1, no top-k or top-p restriction, 512 new-token cap |
| Data | Round-robin SQL examples from zero, low, medium and high training pools |
| Loss | Reverse KL from the student distribution to the teacher distribution at the same student-generated answer positions |
| Training | 250K student input tokens, batch target 8,192, AdamW peak 0.00002, decay 0.01, clip norm 1, seed 42 |
| Pilot evaluation | Same 32 held-out questions under each of four budgets as forward KL |

### Measured results

Reverse KL completed 250,009 additional input tokens across 31 updates.
The baseline below is the same original Qwen2.5-Coder-0.5B-Instruct
checkpoint reported in the off-policy and on-policy forward takeaways.
[Original student baseline](results/common-teacher-comparison.json)

| Budget | SQL correct baseline → reverse | Length baseline → reverse | Format baseline → reverse | SQL correct with forward KL |
|---|---:|---:|---:|---:|
| Zero | 14/32 → 23/32 | 32/32 → 32/32 | 0/32 → 32/32 | 25/32 |
| Low | 19/32 → 23/32 | 0/32 → 32/32 | 0/32 → 32/32 | 23/32 |
| Medium | 19/32 → 21/32 | 0/32 → 32/32 | 0/32 → 32/32 | 22/32 |
| High | 18/32 → 23/32 | 0/32 → 32/32 | 0/32 → 32/32 | 23/32 |
| All prompts | 70/128 → 90/128 | 32/128 → 128/128 | 0/128 → 128/128 | 93/128 |

Median reasoning lengths after reverse KL were 0, 19, 21, and 23 tokens.
The raw comparison keeps the off-policy initializer scores and paired
transitions. Reverse KL improved on the original baseline by 15.63
percentage points in SQL accuracy. Forward KL answered three more prompts
correctly in this pilot. Both met format and length on all 128 prompts.

| Training rollouts | Sampled | Passed format | Passed length | Hit 512-token cap |
|---|---:|---:|---:|---:|
| Zero | 404 | 404 | 404 | 0 |
| Low | 404 | 397 | 398 | 1 |
| Medium | 404 | 398 | 399 | 1 |
| High | 403 | 399 | 399 | 0 |

Training took 12 min 30 sec on an L40S, including 8 min 24 sec sampling
rollouts. It peaked at 24.61 GiB. The run took 15 min 29 sec end to end.
The training and new evaluation GPU time corresponds to about $0.43 at
[Modal list prices](https://modal.com/pricing), excluding CPU, memory and
billing adjustments. The forward and reverse first batches matched in the
reported input and target counts and per-budget rollout metrics.
[Paired scores](results/reverse-comparison.json) · [Training history](results/reverse-train-summary.json) ·
[Modal run](https://modal.com/apps/ansh251/main/ap-AS5VZMNayrLSz8fzcZiZfT)

### Explanation

The student produces the response. The teacher receives the same response
prefix plus the teacher-only examples. The run computes the probability
comparison directly over shared token IDs. Malformed rollouts are kept.
A rollout that hits its length cap contributes its actual generated tokens.

### Limitations

The pilot uses 32 unique held-out SQL questions and one training seed. The
original student baseline reflects the combined offline and online training
stages. The forward and reverse checkpoints can be compared directly here
because they start from the same off-policy checkpoint and use the same
rollout settings.

### Follow-up and open question

The [full comparison](#fullreversetakeaways) used a fresh 2M
off-policy initializer for both directions. It evaluated 3,061 main
questions and 576 separate zero-budget prompts. The 128 prompts here
were a development check. Repeating the full comparison across seeds
would test whether the observed budget differences persist.

</details>

<a id="takeaways"></a>

<details>
<summary>Historical three-budget screen and teacher prompt probes</summary>

This historical screen used 1,728 SQL prompts across zero, low and high.
For the four-budget study, start with the [full comparison](#fullseries).

### Question

Does continued training on a frozen Qwen 7B teacher's next-token probabilities
improve the Qwen Coder 0.5B student's held-out SQL execution, format, and
reasoning-budget adherence?

### Prediction

Direct next-token KL should avoid the specific format failure seen with GOLD.
We expect better format adherence and possibly better execution accuracy after
training. A decrease in training KL by itself cannot answer either question.

### Controlled settings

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

### Measured results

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

See [pilot data](results/pilot.json), the [pilot run](https://modal.com/apps/ansh251/main/ap-WS4yWIwBYDEFE58iZEJGoa),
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
credits, and any billing differences. See [paired metrics and timings](results/comparison.json),
[training history](results/train-summary.json), [the full screen](https://modal.com/apps/ansh251/main/ap-BjkyLx8c4HoFMyzs1E5lTd),
and [Modal pricing](https://modal.com/pricing).

### Explanation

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
[Probe data](results/format-probe.json) · [Probe run](https://modal.com/apps/ansh251/main/ap-xq7KfD4tKTDBNvf35XopBS) ·
[Original generation prompt](../../../pretraining_experiments/qwen_sql_teacher/core.py) ·
[Budget marker insertion](../../../pretraining_experiments/qwen_sql_teacher/export.py)

### Limitations

The screen uses one seed and compares against the starting checkpoint. A
matched cross-entropy continuation is needed to identify an advantage over
further training. The 12-prompt probe covers the opening token paths only,
so it does not establish which reasoning or SQL tokens explain the accuracy
gain.

### Next experiment

This early run improved SQL execution but never learned the required tags.
The teacher checks below led to a [shared instruction pilot](#sharedteacherpilot).
The later [full series](#fullseries) also changed the sampler and evaluation
panel. Its percentages cannot be compared directly with this earlier screen.

### Follow-up teacher prompt check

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

[Instruction results](results/teacher-instruction-check.json) ·
[Worked-example results](results/teacher-worked-example-check.json) ·
[Instruction run](https://modal.com/apps/ansh251/main/ap-EzX8bPrJwjQp3jBxonf9cB) ·
[Worked-example run](https://modal.com/apps/ansh251/main/ap-ahhoVZck1XJ9TXjYmEQOBS)

#### Zero and medium follow-up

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
[Raw results](results/teacher-zero-medium-check.json) ·
[Modal run](https://modal.com/apps/ansh251/main/ap-2yHbUc9SE9jB0dzAQBy2e2)

</details>
