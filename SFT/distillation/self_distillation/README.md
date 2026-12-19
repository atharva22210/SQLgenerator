# Verified self-distillation with our 50M SQL model

## What worked

We started with our 50M SQL model after 8M supervised training tokens.
The model sampled answers to training questions. MySQL checked them against
the reference query on the same database. We kept the first passing answer
per question and trained two independent copies on exactly the same examples.

| Checkpoint | Main matches out of 3,061 | Change from SFT |
|---|---:|---:|
| Starting model | 1,869 | — |
| [Imitate a copy shown the reference SQL](FixedForwardTakeaways.md) | 1,759 | −110 |
| [Train directly on verified answer tokens](FixedCrossEntropyTakeaways.md) | 1,940 | +71 |

The second approach uses cross-entropy. Both approaches are off-policy
because the saved answers stay fixed while the student changes. The
[on-policy experiment](../on_policy_self_distillation/README.md) instead
samples answers as training proceeds.

![Greedy execution accuracy for the 50M model on fixed answers](execution.png)

The main gain came from all three reasoning budgets. Relative to SFT,
cross-entropy added 14 low, 27 medium and 30 high matches. Zero gained 27
on its own panel. These are net changes, so they can hide both gains and losses.

## What changed during training?

![Per-update training loss for fixed forward KL and verified CE](training-loss.png)

The first and last ten updates averaged 0.0526 and 0.0216 nats per answer
token for KL. For CE they averaged 0.1161 and 0.1072. The units are the
same, but the questions differ. KL measures disagreement with the teacher
over the vocabulary. CE measures how surprising the saved answer token is.
A larger drop in one objective does not predict a larger SQL gain. Each
curve uses its own scale. [Sources and plotting method](../Figures.md)

## Why three ordinary attempts?

On 96 training prompts, 34 passed immediately. Among the 62 failures,
a [hinted retry](HintPilot.md) rescued five and a [SQL-first retry](SQLFirstPilot.md)
rescued eight. An ordinary retry rescued thirteen. A third ordinary draw
added five more, for [52 accepted answers](PlainPass3Pilot.md). These are
training-data yields. Held-out accuracy uses one greedy answer per question.

## How the full dataset was built

The [full run](FixedForwardKL.md) used ordinary prompts on every attempt.
The collector considered 32,768 candidates, attempted 22,528 and stopped
after crossing 2.1M verified input tokens. The 13,050 accepted responses
contained 2,162,404 tokens. Each run consumed the same 12,068 examples
before reaching 2,000,097 input tokens. The loss covers only answer tokens.
The database verifies the result on one fixture. It cannot certify every
reasoning step or rule out coincidental matches on empty results.

## Starting point and training source

The generator was `qwen-filtered-high-token-share-8m-20261215-v1`,
our 50M model after supervised fine-tuning. The name refers to its
training data. The checkpoint itself uses our custom architecture.

The [collector](fixed_run.py) joined SQL training questions to populated
MySQL databases and reference queries by source ID. The [verifier](pilot.py)
used the benchmark reference even if a Qwen answer had served as the
supervised target. References stayed out of ordinary prompts. The KL
teacher alone received the reference during optimization.

For zero, an accepted answer needed a budget marker and SQL block.
Low, medium and high also required a nonempty thinking block of at most
55, 79 or 512 tokens respectively. All budgets required a matching query
result. Abstention behavior was outside this evaluation.

## Appendix · historical hint pilot only

The following repair instructions applied to the 96-question pilot.
The full dataset used independent ordinary draws without feedback.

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

## Collection note

[Round two](RoundTwoTakeaways.md) paused during data collection. The
63.38% result above belongs to the completed first round.
