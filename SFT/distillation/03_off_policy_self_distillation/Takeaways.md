# Off-policy self-distillation with verified SQL

[All experiments](../README.md) · [Plots](plots/) · [Results](results/)

<a id="readme"></a>

## What worked

We started with our 50M SQL model after 8M supervised training tokens.
The model sampled answers to training questions. MySQL checked them against
the reference query on the same database. We kept the first passing answer
per question and trained two independent copies on exactly the same examples.

| Checkpoint | Main matches out of 3,061 | Change from SFT |
|---|---:|---:|
| Starting model | 1,869 | — |
| [Imitate a copy shown the reference SQL](#fixedforwardtakeaways) | 1,759 | −110 |
| [Train directly on verified answer tokens](#fixedcrossentropytakeaways) | 1,940 | +71 |

The first run minimized forward KL, a measure of how closely the student
matched a frozen copy that could see the reference SQL. The second used
cross-entropy (CE) to reward the verified tokens directly. Both are off-policy
because the saved answers stay fixed while the student changes. The
[on-policy experiment](../04_on_policy_self_distillation/Takeaways.md#readme) instead
samples answers as training proceeds.

![Greedy execution accuracy for the 50M model on fixed answers](plots/execution.png)

The main gain came from all three reasoning budgets. Relative to SFT,
cross-entropy added 14 low, 27 medium and 30 high matches. Zero gained 27
on its own panel. These are net changes, so they can hide both gains and losses.

## What changed during training?

![Per-update training loss for fixed forward KL and verified CE](plots/training-loss.png)

The first and last ten updates averaged 0.0526 and 0.0216 nats per answer
token for KL. For CE they averaged 0.1161 and 0.1072. The units are the
same, but the questions differ. KL measures disagreement with the teacher
over the vocabulary. CE measures how surprising the saved answer token is.
A larger drop in one objective does not predict a larger SQL gain. Each
curve uses its own scale. [Sources and plotting method](../README.md#rebuild-plots)

## Why three ordinary attempts?

On 96 training prompts, 34 passed immediately. Among the 62 failures,
a [hinted retry](#hintpilot) rescued five and a [SQL-first retry](#sqlfirstpilot)
rescued eight. An ordinary retry rescued thirteen. A third ordinary draw
added five more, for [52 accepted answers](#plainpass3pilot). These are
training-data yields. Held-out accuracy uses one greedy answer per question.

## How the full dataset was built

The [full run](#fixedforwardkl) used ordinary prompts on every attempt.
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

The [collector](self_distillation/fixed_run.py) joined SQL training questions to populated
MySQL databases and reference queries by source ID. The [verifier](self_distillation/pilot.py)
used the benchmark reference even if a Qwen answer had served as the
supervised target. References stayed out of ordinary prompts. The KL
teacher alone received the reference during optimization.

For zero, an accepted answer needed a budget marker and SQL block.
Low, medium and high also required a nonempty thinking block of at most
55, 79 or 512 tokens respectively. All budgets required a matching query
result. Abstention behavior was outside this evaluation.


## What remains open

The [second round](#roundtwotakeaways) collected new verified answers from the 63.38% checkpoint. Training paused before any update. Whether refreshing the answers helps remains unknown.

## Supporting records

Expand a record for its exact settings, evidence and follow-up.

<a id="fixedcrossentropytakeaways"></a>

<details>
<summary>Cross-entropy · exact scores and training costs</summary>

### Question

Can the original 50M SFT student improve by training directly on its own
verified pass@3 answers? How does this compare with the earlier run that
used forward KL from a frozen reference-conditioned teacher on the same
accepted rows?

### Prediction

Cross-entropy directly rewards the saved answer tokens, including tags and
EOS. It may preserve formatting better than the reference-conditioned
teacher did. Any SQL accuracy gain is an empirical question because the
verified answers already came from the starting model.

### Controlled settings

Both runs started from the same 50M SFT checkpoint and used the same
dataset checksum, context eligibility filter, seed, example order, Muon and
AdamW companion settings, learning-rate schedule, and batch size. Both
consumed 12,068 distinct examples and 2,000,097 student input tokens in
122 updates. Cross-entropy used the ordinary prompt and the saved answer
tokens, with no teacher or reference SQL in the student prompt. The
dataset was reused without new generation.

The original student, forward-KL checkpoint, and cross-entropy checkpoint
were scored on the same original SFT queries with the same MySQL judge.
The 576 paired zero-budget prompts remain a separate panel.

### Measured results

| Budget | Baseline SQL correct | Forward KL | Cross-entropy |
|---|---:|---:|---:|
| Low | 967/1,343 | 919/1,343 | 981/1,343 |
| Medium | 566/973 | 528/973 | 593/973 |
| High | 336/745 | 312/745 | 366/745 |
| Main panel | 1,869/3,061 (61.06%) | 1,759/3,061 (57.46%) | 1,940/3,061 (63.38%) |
| Zero, separate panel | 324/576 (56.25%) | 346/576 (60.07%) | 351/576 (60.94%) |

| Metric on the main panel | Baseline | Forward KL | Cross-entropy |
|---|---:|---:|---:|
| Format adherence | 3,031/3,061 | 2,927/3,061 | 3,035/3,061 |
| Length adherence | 2,824/3,061 | 2,607/3,061 | 2,857/3,061 |
| Responses ending at the output limit | 30 | 104 | 25 |

Cross-entropy training took 1 min 58 sec and peaked at 2.66 GiB allocated
on an A10. The evaluation stage took 10 min 56 sec, including generation,
CPU scoring, and checkpoint preparation. The end-to-end run took 13 min 01 sec.
[Full matched results](results/fixed-cross-entropy-results.json) ·
[Modal run](https://modal.com/apps/ansh251/main/ap-WqF7VK9HhPAG7nrphPNwzH)

![Training loss on the matched verified answers](plots/training-loss.png)

These are separate training objectives on the same examples. Each panel
shows 122 updates, with a trailing ten-update mean. Compare downstream
[execution accuracy](plots/execution.png) to decide which target helped.

### Explanation

Cross-entropy added 71 correct main-panel queries over the original SFT
checkpoint and 181 over forward KL. It improved SQL execution at every
budget and retained the original student's format and length performance
overall. The shared dataset therefore can support a measured gain in this
configuration. Changing the targets from the reference-conditioned
teacher's probabilities to the verified answer tokens changes the outcome
substantially.

### Limitations

This comparison isolates the two tested training objectives as implemented.
It does not separate the effect of teacher prompt design from forward KL
in general. The scores cover one seed and one evaluation fixture per
question. The verifier supports the SQL result on that fixture without
certifying the explanation or query equivalence on every possible database.

### Follow-up and open question

The [second round](#roundtwotakeaways) used this checkpoint to collect
fresh verified responses. Collection stopped before training. A repeat
seed of the original run would address a different question, namely how
stable the first gain is.

</details>

<a id="fixedforwardtakeaways"></a>

<details>
<summary>Forward KL · execution and format regression audit</summary>

### Question

Does the original 50M SFT checkpoint improve on held-out SQL questions
after learning from its own verified answers, scored by a frozen copy
with access to the training reference query?

### Prediction

Repeated ordinary sampling should add verified answers, and the fixed-data
KL run may improve execution while preserving format and budget adherence.
Generation coverage alone cannot establish a learning gain.

### Controlled settings

The original `qwen-filtered-high-token-share-8m-20261215-v1` 50M SFT model
generated every candidate. Each question had at most three ordinary
attempts, stopping as soon as one passed. The frozen dataset contains one
accepted row per source ID, with no hints in the student prompts. The
trainable model starts from the same SFT weights. A frozen copy sees
reference SQL and scores the same saved answer tokens. The student trains
with assistant-only forward KL. See the [run plan](#fixedforwardkl).

Both checkpoints were scored on the same archived 3,061 low/medium/high
prompts and the separate 576 zero prompts, with greedy decoding and the
same MySQL scorer. The earlier historical result used a different judge
with an empty-result column check. The matched baseline below was scored
with the same judge as the trained checkpoint.

### Measured results

| Attempt | Answers generated | New verified answers |
|---|---:|---:|
| First | 22,528 | 9,865 |
| Second | 12,663 | 2,150 |
| Third | 10,513 | 1,035 |
| Total | 45,704 | 13,050 |

The frozen data contains 2,162,404 student input tokens. Accepted rows by
budget were 3,273 zero, 4,083 low, 3,098 medium, and 2,596 high. Of the
accepted rows, 3,501 matched an empty or all-NULL fixture result. The
student consumed 12,068 distinct examples and 2,000,097 input tokens in
122 updates. Training took 3 min 51 sec and peaked at 2.87 GiB allocated
GPU memory.

| Budget | Baseline SQL | Trained SQL | Baseline length → trained | Baseline format → trained |
|---|---:|---:|---:|---:|
| Low | 967/1,343 | 919/1,343 | 1,244 → 1,139 | 1,338 → 1,314 |
| Medium | 566/973 | 528/973 | 852 → 782 | 965 → 927 |
| High | 336/745 | 312/745 | 728 → 686 | 728 → 686 |
| Main panel | 1,869/3,061 | 1,759/3,061 | 2,824 → 2,607 | 3,031 → 2,927 |
| Zero, separate subset | 324/576 | 346/576 | 572 → 571 | 572 → 571 |

[Full data, training, and evaluation metrics](results/fixed-forward-full-comparison.json) ·
[Modal run](https://modal.com/apps/ansh251/main/ap-ogzcnXYVyqgC3dTbAbZKSU)

![Training loss on the matched verified answers](plots/training-loss.png)

These are separate training objectives on the same examples. Each panel
shows 122 updates, with a trailing ten-update mean. Compare downstream
[execution accuracy](plots/execution.png) to decide which target helped.

### Explanation

Main-panel SQL accuracy fell from 61.06% to 57.46%. The model lost 344
previously correct main-panel answers and gained 234. Zero improved from
56.25% to 60.07%, with 45 gains and 23 losses. Main-panel length adherence
fell from 92.26% to 85.17%. Truncated outputs increased from 30 to 104
on the main panel.

The fixed verified dataset did not translate into better execution across
the reasoning budgets under this forward-KL setup. The 16-example
[teacher-context check](results/teacher-context-check.json) showed that adding the
reference changed the teacher's probabilities and reduced its probability
on the exact sampled SQL. A different but equivalent query can still be
a valid target, so that check does not establish a cause of the regression.

#### Where the regression occurred

The two scored journals have identical prompt IDs and order. On the
3,061-query panel, combined format and length passes fell from 2,824 to
2,607. Completed answers with valid tags but too much thinking rose from
207 to 320, and output-cap hits rose from 30 to 104. Another 30 trained
outputs ended without passing format. Repetition appeared in inspected
truncated outputs. Among the 2,499 prompts on which both checkpoints
passed format and length, correct queries still fell from 1,588 to 1,535.

A read-only CPU audit selected 36 baseline-correct, format- and
length-adherent held-out answers across low, medium, and high. It used
12 stable prompts, 12 adherence regressions, and 12 runnable SQL
regressions. The three conditions scored identical saved response
prefixes. On the 12 adherence regressions, mean probability on the
saved closing thinking tag was 98.99% with the original checkpoint,
95.55% with the reference-conditioned teacher, and 94.91% with the
trained student. All three retained approximately 100% EOS probability
after the saved complete answer. On the 12 runnable SQL regressions,
mean per-token negative log probability of the original correct SQL
was 0.040, 0.064, and 0.055, respectively. Lower is more favorable.

This is a diagnostic selected by observed outcome. It shows the direction
in which the teacher prompt and continued training shifted the measured
probabilities. It does not establish the population average or prove
that a particular probability shift caused the free-generation failure.
Another equivalent SQL answer can legitimately have different tokens.
The saved-prefix EOS check says little about whether a repetitive rollout
will reach a valid ending. References in this audit were used only after
training to diagnose the checkpoints.
[Audit data](results/fixed-forward-regression-audit.json) ·
[Modal audit](https://modal.com/apps/ansh251/main/ap-THPUcsMxcaW3ijPDVopPii)

### Limitations

This run changes the training answers and the loss at the same time. It
does not separate effects from selecting already successful student
outputs, the reference-conditioned teacher prompt, or the amount of
additional training. A result match on a single fixture can be weak,
especially for empty or all-NULL results. The verifier does not validate
each reasoning statement. Results cover one seed.

### Next experiment

The [matched cross-entropy run](#fixedcrossentropytakeaways) started from the same SFT weights and solved 181 more questions than this KL run. Both runs used the same verified answers.

</details>

<a id="fixedforwardkl"></a>

<details>
<summary>Dataset construction, optimizer and provenance</summary>

### Why this experiment

We want to see whether the 50M SFT model benefits from learning on its own
verified answers. The [pass@3 check](#plainpass3pilot) supports up to three
independent draws per training prompt without adding a repair prompt. We
verify each candidate and stop sampling once that prompt has passed.

### Dataset construction

The source data has roughly 40,000 original SQL questions, with direct and
reasoning versions in the published training pool. The full run can draw up
to 8,192 existing prompts per budget. It uses balanced prompt shards of 256
per budget, stops collection after enough verified input tokens, and keeps
one passing answer and the original prompt for each ID. The reference SQL
and fixture are joined from training records only. No training references,
fixtures, or hints enter the ordinary student prompt.

The collector aims for 2.1M verified input tokens to allow for additional
teacher context and whole-example boundaries. The trainer checks the frozen
dataset's checksum and that it has 2M usable tokens after context filtering.
It shuffles once with seed 42 and consumes examples without repeating
them. The actual dataset and its per-attempt and per-budget counts are saved
under `/vol/sft/distillation/self_distillation/fixed-plain-three-draw-2m-v1/`.

### Forward KL and evaluation

The student starts from the existing 50M SFT weights. A frozen copy sees
the same user prompt plus the training reference SQL. Each model scores the
same saved response tokens. The next-token KL is averaged over response
positions and the same tokenizer is used on both sides. The student uses
2M input tokens, a 16,384-token batch target, Muon with peak learning rate
0.0003, AdamW companion rate 0.00003, 3% warmup, cosine decay, and gradient
norm clipping at 1.

Score the original 50M SFT checkpoint and the trained checkpoint with the
same ordinary prompts and MySQL judge. Use the original 3,061-query
evaluation and report the separate paired 576 zero-budget prompts. No
updates or new generations from the student enter the frozen dataset
during training. The matched cross-entropy run below used exactly the
same verified answers and a different target at each answer position.

### Status

The frozen dataset, 2M-token training run, and both full evaluations
are complete. See the [measured takeaway](#fixedforwardtakeaways) and
[full results](results/fixed-forward-full-comparison.json).
[Modal run](https://modal.com/apps/ansh251/main/ap-ogzcnXYVyqgC3dTbAbZKSU)

A read-only [teacher context check](results/teacher-context-check.json) scored 16
accepted training responses with and without reference SQL. The mean
negative log probability per generated SQL token was 0.055 under the ordinary
prompt and 0.115 under the reference prompt. The reference changes the signal
and does not always favor the exact sampled query. Equivalent SQL can use
different words or operations. This probe does not measure whether training
with the reference improves execution on held-out prompts. [Modal run](https://modal.com/apps/ansh251/main/ap-ogzcnXYVyqgC3dTbAbZKSU)

### Matched cross-entropy comparison

The second run used cross-entropy. It reused the verified
pass@3 dataset and the original 50M SFT checkpoint. Both runs used the same
example order, context eligibility filter, optimizer, learning-rate
schedule, batch size, and 2M student input-token budget as forward KL.
The saved assistant tokens and EOS are the targets. The student receives
the ordinary prompt with no hint or reference SQL. The comparison checks
that the two runs processed the same number of examples, updates, and
input tokens, and that the dataset checksum agrees.

We reused the matched baseline and evaluated the new checkpoint on the same
3,061 original queries and 576 paired zero-budget prompts. Estimated
training and evaluation GPU cost before launch was $0.20 to $0.40 at
[Modal list prices](https://modal.com/pricing), with CPU and memory
charged separately. The evaluation is complete. See the
[matched cross-entropy takeaway](#fixedcrossentropytakeaways). [Modal cross-entropy run](https://modal.com/apps/ansh251/main/ap-WqF7VK9HhPAG7nrphPNwzH)

</details>

<a id="hintpilot"></a>

<details>
<summary>Pilot · hint-assisted retries</summary>

This collection pilot tested whether a hint could rescue first-attempt
failures. The subsequent [matched retry comparison](#sqlfirstpilot)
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
[Summary data](results/hint-pilot-summary.json) ·
[Modal run](https://modal.com/apps/ansh251/main/ap-VuaI6Mtb1YN0X3Hqg35VBO)

</details>

<a id="sqlfirstpilot"></a>

<details>
<summary>Pilot · repair SQL before explaining it</summary>

We reused the 62 failed prompts from the [first regeneration pilot](#hintpilot)
and kept the 50M SFT checkpoint frozen. We tested an ordinary second draw
and a two-stage repair against the already saved one-step hinted retry.
Both first stages used the same per-row retry seed and sampling temperature.
The prompts differ, so matching the seed does not make all token draws
identical.

For the two-stage method, the first step asks for direct SQL and gives the
same type of feedback as the prior hinted retry. The result must match the
training fixture before the next step. At zero, we keep the verified SQL
in the requested zero format. At the other budgets, we ask for a
budget-limited explanation of that exact query, keep the verified SQL
unchanged, and run the normal verifier again.

| Original budget | Failed first attempt | Unhinted retry passed | One-step hint passed | SQL-first query matched | SQL-first final answer passed |
|---|---:|---:|---:|---:|---:|
| Zero | 14 | 4 | 2 | 2 | 2 |
| Low | 12 | 3 | 1 | 1 | 0 |
| Medium | 17 | 3 | 0 | 4 | 4 |
| High | 19 | 3 | 2 | 2 | 2 |
| Total | 62 | 13 | 5 | 9 | 8 |

An ordinary retry rescued 21.0%, the one-step hinted retry 8.1%, and the
two-stage method 12.9%. SQL-first found four accepted answers that the ordinary retry missed.
The union was 17 of 62. These are paired pilot counts from one draw per
strategy.
The SQL-first strategy uses an additional generation for each matching
nonzero-budget query.

One low-budget query matched, but its explanation used 56 tokens and failed
the 55-token cap. Two of the eight accepted SQL-first answers matched empty
results. Manual inspection also found explicit explanation-SQL contradictions.
One medium explanation claimed an AVG and GROUP BY, although its query
only joined two tables and selected a column. One high explanation claimed
coverage of two countries, while its query filtered to Mexico only. Execution
agreement and formatting checks cannot catch either explanation error.

The follow-up made 131 additional generations and reused the saved one-step
hinted retry. Its resumed run took 2 min 42 sec, including cached stages.
A SQL parser recursion error on a generated query interrupted the first
attempt. The scorer now rejects such candidates and still fails the run
on fixture or reference errors. The follow-up reused the saved generations
after that fix. No model training was run.

### Relation to previous methods

[STaR](https://arxiv.org/abs/2203.14465) uses the known answer to elicit an
explanation when the model fails to solve a training question. This
motivates giving our model an already verified query before writing a
budget-specific explanation. [ReST-EM](https://arxiv.org/abs/2312.06585)
uses generate, filter, and train, so repeatedly sampling ordinary answers
and applying the verifier is also a useful control.
[SQL-PaLM](https://arxiv.org/abs/2306.00739) uses execution feedback
as a selection idea for text-to-SQL, with its own evaluation setup.

### Decision and follow-up

The [ordinary retry pilot](#plainpass3pilot) followed the decision
below. The full dataset used ordinary draws, with no repair text.

#### Original decision

Use an ordinary second draw as the default retry in the next dataset
check. Keep SQL-first as a candidate fallback for the budgets where it
added coverage, with a separate check of whether its explanation agrees
with its SQL. Do not mix these constructed traces into the training
dataset based on the fixture result alone.

[Follow-up scores](results/sql-first-followup-summary.json) ·
[Modal run](https://modal.com/apps/ansh251/main/ap-evLQJVoqLAHgeJgWLjA68S)

</details>

<a id="plainpass3pilot"></a>

<details>
<summary>Pilot · three ordinary draws</summary>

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

The [full collection](#fixedforwardtakeaways) kept this rule.
Here pass@3 means the cumulative number with at least one accepted answer
in at most three attempts. Only first-time successes count as additions.

[Machine-readable counts](results/plain-pass3-summary.json) ·
[Modal run](https://modal.com/apps/ansh251/main/ap-YrdLGQKWsm80NDAcphQhgu)

</details>

<a id="roundtwotakeaways"></a>

<details>
<summary>Paused second round · saved data and remaining work</summary>

### Question and prediction

Can the [first CE checkpoint](#fixedcrossentropytakeaways) improve on
1,940/3,061 matches by learning from its own fresh verified answers?
Retries may add harder examples. Their effect on held-out accuracy is unknown.

### Settings and saved data

The generator was the 63.38% checkpoint. Each retry used a new seed on the
ordinary prompt. Only failures advanced. A pass required matching the
reference result on the MySQL fixture, valid tags and the requested length.

The December 18 volume audit found 31 complete three-attempt shards.
Of 31,527 questions, 15,323 passed on the first attempt, 2,530 more on
the second and 1,198 more on the third. These 19,051 accepted answers
contain 3,161,868 input tokens.

### Limitations and next step

Collection stopped when the Modal workspace reached its spending limit.
Two further shards had first and second attempts scored. Seven shards had
fourth-attempt scores, adding 145 passes from 2,821 remaining failures.
These partial counts have different denominators. No combined dataset,
second-round checkpoint or evaluation was produced.

The agreed next step is to consolidate existing successes once per question,
including fourth attempts, without further collection. Start from the same
63.38% checkpoint, train with CE for 2M additional input tokens and evaluate
the main and zero panels separately. No training has started.

[Initial collection](https://modal.com/apps/ansh251/main/ap-e9ROZ5mikBwjFw0tgSQH6U) ·
[Fourth attempts](https://modal.com/apps/ansh251/main/ap-MYhvP91gbnH3L5c3NXXe7m)

</details>

<a id="templates"></a>

<details>
<summary>Historical repair prompt templates</summary>

The following repair instructions applied to the 96-question pilot.
The full dataset used independent ordinary draws without feedback.

### Retry prompt templates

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

</details>
