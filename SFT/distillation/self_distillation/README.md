# Verified self-distillation with our 50M SQL model

## Question and prediction

Can the 50M model learn from its own verified answers? Can training-time
feedback rescue questions on which its first answers fail? We expect retries
to increase the number of usable training prompts. We will separately measure
whether training improves SQL accuracy from the ordinary prompt.

## Starting point and training source

Start from `qwen-filtered-high-token-share-8m-20261215-v1`, our existing
50M SFT checkpoint that already knows the tags. Use existing SQL **training**
questions, schemas, populated MySQL fixtures, and the original reference
SQL joined by source ID. The SQL reference for scoring comes from the
benchmark fixture, even when a Qwen answer was used as an SFT target. Reuse the
[read-only MySQL result judge](../../../pretraining_experiments/mysql_sft_pilot/judge.py:30).
Check that each reference runs before using its fixture. Record fixture and
reference failures separately.

Keep the ordinary student input: thinking budget, schema, and question.
Use all four budgets. At zero require a budget marker and a SQL block.
At low, medium, and high require the budget marker, a nonempty thinking
block, and a SQL block. Apply the existing maximum thinking lengths of
55, 79, and 512 student tokens. Use the existing evaluation sets as held-out
data. This SQL dataset does not verify abstentions.

## Build the fixed training dataset

1. **Generate the first attempt.** Sample one answer per prompt from the
   frozen starting 50M SFT checkpoint, using only its ordinary input. Save the answer and
   its stop reason.
2. **Verify.** Require a complete answer, the requested format, and length
   adherence. Execute extracted read-only SQL against the fixture. Accept
   a candidate only if its result matches the reference result and the
   format and length checks also pass.
3. **Retry a failed first attempt once.** Give that same frozen checkpoint
   its original input, its failed answer, and one outcome-specific hint.
   Sample one retry and run the same verifier again.
4. **Keep one passing response per source ID and budget.** Keep the first
   answer if it passes. Otherwise, keep the retry if it passes. If both
   fail, save the failure record and leave the prompt out of the accepted
   dataset. Record first-attempt and hint-assisted successes separately.

## Retry prompt templates

Use the 50M checkpoint's usual `User:` and `Assistant:` delimiters. Keep
the original budget, schema, and question in the user message. Append one
repair block before the assistant cue. Keep the failed answer inside that
block so the model can see what it should repair.

```text
Previous answer:
{failed_answer}

Feedback:
{one_hint}

Write a complete replacement answer for the original question.
Begin with <budget>{budget}</budget>.
{thinking_rule}
Put one read-only MySQL query inside <sql> and </sql>.
```

Set `thinking_rule` to “Do not include a thinking block.” for zero and
“Put your reasoning inside <think> and </think> and use at most {cap}
reasoning tokens.” for low, medium, and high. In every case return the
whole response, including the tags, so the same verifier can score it.

| First attempt outcome | Text for `one_hint` |
|---|---|
| SQL returned the reference result but format or length failed | “Your SQL returned the expected result. Keep the query and fix the response: {specific format or length failure}.” |
| SQL ran but returned different rows | “Your query ran but returned a different result from the reference on the training fixture. Use this reference query to repair your answer: {reference_sql}.” |
| SQL was rejected or failed to run | “Your query could not be evaluated: {short parser or MySQL error}. Check the schema and repair the query.” |
| No complete SQL could be extracted | “No complete SQL query was found. Return one complete query inside the SQL tags and follow the requested budget.” |

Choose one row per failed attempt. Prefer the first row when the SQL already
passes the result check. Report infrastructure or reference failures
separately from model failures. Where possible, use a short actionable error
such as an unknown column rather than raw server logs. Record separately
whether the repair included the complete reference SQL.

An accepted row contains the **ordinary prompt** and the **accepted assistant
response**. Store the source ID, requested budget, generating checkpoint,
sampling settings, candidate IDs, stop reasons, verifier outcomes, and
whether a hint was used alongside it. Keep retry hints and reference SQL in
separate teacher-only metadata. An answer rescued by seeing the reference
still counts as assisted, even when it passes every check.

Execution agreement tests the rows on one fixture. Track empty and all-null
matches as weaker evidence, and inspect samples of those matches and rescued
answers before scaling. For the initial check, report the counts without
silently changing the acceptance rule. Keep first-pass and rescued acceptance
rates per budget and report how many unique questions contributed answers.

## Use the accepted data for training

A verified dataset supplies **which answer prefixes to score**. Forward or
reverse KL also needs a **teacher distribution** at each prefix. Freeze a
copy of the initial 50M SFT checkpoint for that job. The teacher gets the
ordinary prompt plus the training reference SQL. The trainable student gets
the ordinary prompt. Both score the same accepted answer tokens using the
same tokenizer. The additional context gives the teacher information that
the student must learn to use indirectly.

| Experiment | Training objective |
|---|---|
| Verified self-distillation with forward KL | Match the frozen reference-conditioned teacher's next-token distribution on accepted prefixes. |
| Verified self-distillation with reverse KL | Use the same scoring setup and reverse the KL direction. |
| Supervised control | Apply cross-entropy to the accepted answers under the ordinary prompt. This measures what the dataset achieves on its own. |

For the first comparison, freeze one accepted dataset and start all
conditions from the same SFT checkpoint. Forward and reverse KL can then
be compared on the same examples. This is **fixed-dataset, off-policy
self-distillation during training**. The initial SFT policy generated the
responses, but the student that receives updates does not regenerate them. If we later refresh the candidates from
each updated student, call that **online verified self-distillation** and
log the generating checkpoint for each round. Verification filters those
rollouts, and retry prompts contain extra hints, so report those two sources
separately.

## First pilot

Begin this only after the [three full Qwen runs and their full evaluations](../qwen_off_policy_forward_kl/FullSeries.md).
Use **96 training prompts, 24 per budget**, sampled across source families.
Generate exactly 96 first attempts and up to 96 retries, for **at most
192 candidate generations**. This is a dataset pilot with no optimizer
updates. Measure first-pass accuracy out of all first attempts, rescue
rate out of failed first attempts overall and by hint type, final coverage
by budget, failure counts, generation and judging time, and sample quality.
A rescued attempt measures the yield of the hinted retry. It does not
isolate the effect of the hint from sampling a second answer. If we need
that comparison, test a matched unhinted retry on a separate pilot.
On a subset,
compare the frozen teacher with and without the reference SQL to check whether
access to the reference produces a useful training signal.

If the pilot supplies enough diverse verified rows, start with forward KL
and the supervised control on the same accepted data. Keep reverse KL as a
separate comparison with the same initializer, rows, and student-token
budget. Evaluate trained checkpoints using the existing SFT evaluation,
with the ordinary prompt and no training references or hints.

The [96-prompt pilot](HintPilot.md) completed. It kept 34 first answers
and rescued five more with a single hint-assisted retry. The 39 accepted
answers are saved as a fixed pilot dataset. No distillation training has
started from this dataset.

## Fixed-dataset forward KL experiment

See the [full run record](FixedForwardKL.md) and the separate
[pass@3 pilot](PlainPass3Pilot.md).

**Question.** Can the original 50M student improve by training on its own
verified answers, with next-token targets from a frozen copy that sees the
reference SQL? Does a third independent attempt add enough verified examples
to justify its generation cost?

**Data recipe.** Use the existing training pool with its zero, low, medium, and
high budget labels. Sample an ordinary answer. Retry only failures from the
same prompt with a new seed, up to three total attempts. Apply the same SQL
result, format, and length checks each time. Keep one accepted answer per
prompt. Record accepted additions after each attempt. Do not include the
hint-assisted or SQL-first explanations in this dataset.

The original pool contains roughly 40,000 source questions. It is possible to
make roughly 140,000 question-and-budget variants by prompting some questions at
additional budgets. These are repeated questions under different instructions.
For the first 2M-token run, use the existing budget assignments and measure
how many verified tokens we can collect before expanding the prompt pool.

**Run order.** Measure pass@3 on the same 96-question pilot first. Then construct
a larger corpus in balanced batches, keeping the generator fixed. Freeze
the accepted dataset before training. The forward-KL run starts from the same
50M SFT checkpoint and targets 2M student input tokens. The frozen teacher gets
the training reference SQL in its prompt. The trainable student gets the
ordinary prompt. Both score the same saved answer prefixes. Evaluate with the
ordinary prompt on the existing original SFT evaluation.

**Comparison.** The original SFT checkpoint is the reporting baseline.
A later on-policy variant will generate new answers from the updated student.
Keep equal starting checkpoints, teacher context and train-token budgets when
comparing the fixed and refreshed data. Report full-run results in a takeaway.
Keep pass@3 development evidence in a separate pilot record.
