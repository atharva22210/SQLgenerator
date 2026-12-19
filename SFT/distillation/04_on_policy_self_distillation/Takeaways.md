# On-policy self-distillation with a pruned schema

[All experiments](../README.md) · [Plots](plots/) · [Results](results/)

<a id="readme"></a>

The model starts with a natural-language question, a database schema and a
budget for reasoning. Its job is to generate SQL that returns the same result
as a reference query on a MySQL test database. After supervised fine-tuning
(SFT) on 8M input tokens, it solved **1,869 of 3,061 held-out questions
(61.06%)**. Can we improve it without calling a larger model?

We tried two ways to learn from the model itself. The strongest result came
from **keeping answers that passed a database check and training on their
tokens**. That reached 63.38%. Teaching the model to imitate a copy with a
pruned schema reached 60.31% in the wider 2M run. Below we trace where the
second approach lost ground and what the comparison can establish.

## 1. What information can a teacher add?

We froze a copy of the SFT checkpoint. During training only, we could use
the reference SQL to simplify its input. We predicted that removing
irrelevant schema choices would make the teacher more reliable. We first
tested three hints on the same 128 training questions, with 32 per reasoning
budget (zero, low, medium and high).

![Changes to fresh answers and recovery of failed SQL](plots/teacher-checks.png)

**Fresh answers, left.** The ordinary prompt solved 56 questions. Keeping
relevant tables and columns fixed eight answers and broke six, for 58
correct. Listing SQL operations produced 53 correct. Masking names and
values in a query skeleton produced 46. Only pruning advanced to training.
A two-question lead on a small sampled panel gives weak evidence of an
advantage. [Generation results](#generationtakeaways) · [Six regressions](#schemaregressionaudit)

**Partly written answers, right.** We selected 12 failed answers with
usable SQL, kept the preceding response and a fraction of its SQL tokens,
then sampled eight endings per condition. At 25%, the full schema solved
three questions at least once, versus one with pruning. Later cuts tied.
A cut can fall before or after the first error. Some retained text may
already rule out any correct ending. [Continuation method](#continuationtakeaways)

## 2. How can two different prompts share a prefix?

Only the student generates an answer during on-policy training. For each
next-token prediction, both models see exactly the same answer so far.

```text
Student   full schema   + question + budget  │ same student answer so far → student probabilities
Teacher   pruned schema + question + budget  │ same student answer so far → teacher probabilities
```

The diagram groups the input fields schematically. The two prompts can
have different lengths. The [loss code](../03_off_policy_self_distillation/self_distillation/fixed_run.py)
aligns positions relative to the start of each answer.

1. Sample 64 answers from the current student, 16 per reasoning budget.
2. Replay the student tokens under both prompts. Include answer tags,
   reasoning, SQL and any generated end token. Exclude prompts and padding.
3. At each position compute forward KL, the average log probability ratio
   of teacher to student weighted by the teacher's vocabulary probabilities.
   A score of zero means the distributions agree. A wrong SQL answer can
   still have zero KL if both models agree on every prediction.
4. Update only the student. Generate the next batch with the new weights.

**On-policy** describes who wrote the answer prefixes. **Forward** describes
which distribution weights the loss. The earlier [NLL check](#prefixtakeaways)
measured surprise at the one token the student actually wrote. KL compares
all possible next tokens. Neither score tells us whether a query executes.

## 3. Did closer agreement produce more correct SQL?

The wider run solved **1,846 of 3,061** questions. It lost 23 matches
relative to SFT. The matched fixed-data CE run solved 1,940. Both started
from SFT, but the two recipes differ in both data selection and objective.

Every checkpoint uses the ordinary prompt and the same greedy evaluation.
The main panel includes low, medium and high budgets. We report the
576 zero-budget questions separately. A match on one database can miss
semantic errors, particularly if both queries return empty results.

- [250K screen](#forwardkltakeaways) gained 35 matches. The
  [capped 2M run](#fullforwardkltakeaways) lost 35. They started from
  SFT with separate learning-rate schedules. We cannot locate a peak or
  infer a decline within a single run from these endpoints.
- [Wider 2M run](#widetakeaways) replaced 11,008 draws from 1,024
  questions with 10,944 distinct questions. It regained 12 matches overall.
  Low gained 28, medium gained six and high lost 22 relative to capped 2M.
  The 2M budget counts student prompt and answer tokens. The [coverage
  audit](#coveragetakeaways) separates eligible questions from draws.
- [Fixed-data comparison](../03_off_policy_self_distillation/Takeaways.md#fixedcrossentropytakeaways)
  trained on the same 12,068 verified responses in both runs. Forward KL
  used a reference-conditioned teacher. Cross-entropy rewarded the actual
  verified tokens. Their difference combines the target and teacher context.
  The on-policy runs also changed how answers were collected.

## 4. What did the student learn?

![Fixed-prefix KL and changes in correct answers per budget](plots/diagnostics.png)

We replayed the same archived answers at every checkpoint. The wider run
reduced held-out KL from 0.02995 to 0.01967 nats per token, about 34%.
It still lost 23 matches versus SFT. The left panel measures imitation
on 128 held-out and 128 original training prompts. The right counts gains
minus losses on the larger evaluation. The wider run may never have seen
some original training prompts. [Probe details](#probetakeaways)

![Wide run per-update loss, learning rate, gradient norm and generation cap hits](plots/training-wide.png)

The thin lines show individual updates and the heavy lines average five
updates. The loss here follows fresh student answers, so the questions and
prefixes change. Use the fixed probe above for comparisons across models.

The [paired results](#widetakeaways) narrow the next question. In the
wider run, execution failures cost 39 net matches, runnable wrong results
improved by 16 and missing SQL broke even. These counts classify the
incorrect side of each changed answer. They do not establish why it failed.

## 5. What would distinguish a weak teacher from limited student capacity?

A small teacher advantage and weak recovery make teacher quality a plausible
bottleneck. The verified-token gain shows the student can learn more with
different supervision. One seed and three hint designs cannot establish a
capacity ceiling. We also lack a full-panel teacher comparison.

Two questions remain open. Which database errors caused the net loss,
and how often does the teacher solve a question the student misses on
a representative held-out panel? The 128-prompt training pilot cannot
provide that estimate.

A separate [verified self-training follow-up](../03_off_policy_self_distillation/Takeaways.md#roundtwotakeaways)
used the 63.38% CE checkpoint to generate fresh answers. That study paused
during collection. There is no second-round accuracy result.

## Rebuild the plots offline

From this folder, run `python plot_training.py` with Python 3.13 and
Matplotlib 3.10.8. It reads the saved JSON summaries here and the sibling
fixed cross-entropy results. No Modal or W&B access is required.

## Supporting records

Expand a record for its exact settings, evidence and follow-up.

<a id="widetakeaways"></a>

<details>
<summary>Wider 2M run · setup and paired outcomes</summary>

### Question and prediction

Does drawing fresh questions remove the loss seen after repeated visits to
1,024 prompts? If repetition drove the drop, main accuracy should beat
59.92%, with fewer low-budget losses. The starting SFT scored 61.06%.

### Controlled settings

[Training code](on_policy_self_distillation/train.py) uses the same initialization, frozen teacher,
schema pruning, 2M schedule, A10 and 16 draws per budget per update.
[Panel preparation](../03_off_policy_self_distillation/self_distillation/pilot.py) considers all training
sources, assigns one budget per question and keeps the existing reference
and 2,048-token prompt checks. Shuffle each budget without replacement
until it wraps. W&B is disabled.

### Measured results

[Modal run](https://modal.com/apps/ansh251/main/ap-SUf3nMHNVO7kL4EqB7JpkZ)
prepared 39,659 of 39,755 questions. The combined preparation checks
excluded 96. Pruning left 16,168 prompts unchanged. The eligible pool has
23,491 questions (5,893 zero, 5,544 low, 5,845 medium, 6,209 high).

Training took 58 min 02 sec on one A10. The [saved run](results/forward-kl-wide.json)
visited 10,944 distinct questions in 171 updates and 2,008,313 input tokens.
That is 27.5% of published questions. Total elapsed time was 73 min 17 sec.

| Panel | SFT | Capped 2M | Wide 2M | Wide gains / losses vs SFT |
|---|---:|---:|---:|---:|
| Main | 1,869 | 1,834 | 1,846 | 199 / 222 |
| Low | 967 | 934 | 962 | 78 / 83 |
| Medium | 566 | 558 | 564 | 66 / 68 |
| High | 336 | 342 | 320 | 55 / 71 |
| Zero, separate | 324 | 337 | 324 | 30 / 30 |

![Wide run forward KL, schedule, gradients and truncations](plots/training-wide.png)
![Fixed panel KL and net matches](plots/diagnostics.png)

### Explanation and limitations

Main accuracy rose from 59.92% to 60.31%, below SFT at 61.06%.
Low recovered 28 matches versus capped training, medium recovered six
and high lost 22. The original low-budget drop diminished, but widening
alone did not restore overall performance. One seed and a different mix
of questions limit causal claims.

Across main-panel flips, execution failures accounted for 104 losses and
65 gains. Runnable wrong answers accounted for 113 losses and 129 gains.
Missing SQL accounted for five on each side. These counts describe the
incorrect side of each flip. They exclude queries that stayed incorrect.

### Next experiment

Group execution errors by database message, especially on medium and high.
Check whether identifiers are absent from the full schema, whether pruning
removed needed context, or whether syntax failed. Only prioritize changing
the schema hint if the errors implicate schema choices.

</details>

<a id="generationtakeaways"></a>

<details>
<summary>Pilot · three hints on 128 questions</summary>

### Question

Does a frozen 50M SFT checkpoint generate better SQL when its training
prompt includes a pruned schema, the reference's operations, or a masked
SQL skeleton?

### Prediction

Before inference, we expected schema pruning to help most where it removed
irrelevant tables. Operation and skeleton hints could reduce uncertainty
about query structure if the checkpoint understood the additional fields.

### Controlled settings

One fixed panel of 128 distinct training families, with 32 questions per
thinking budget. Each condition uses the same 50M SFT checkpoint, per-row
seed, temperature (0.8), top-p (0.95), 768-token cap, ordinary task and
MySQL fixtures. We measure execution matches separately from format,
length, truncation, and joint acceptance. See the [pilot protocol](#readme).

### Measured results

Each budget column shows SQL matches out of 32. The remaining counts use
the full 128 questions. Gains and losses are paired against the ordinary
prompt. Acceptance requires SQL, format, and length to pass.

| Context | Zero | Low | Medium | High | SQL correct | Gains | Losses | Accepted | Format | Length | Cap hits | Weak matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ordinary | 15/32 | 21/32 | 12/32 | 8/32 | 56 | 0 | 0 | 52 | 128 | 121 | 0 | 12 |
| schema | 17/32 | 20/32 | 10/32 | 11/32 | 58 (+1.56 pp) | 8 | 6 | 56 | 128 | 123 | 0 | 14 |
| operations | 15/32 | 21/32 | 10/32 | 7/32 | 53 (-2.34 pp) | 4 | 7 | 49 | 128 | 121 | 0 | 11 |
| skeleton | 8/32 | 16/32 | 12/32 | 10/32 | 46 (-7.81 pp) | 11 | 21 | 41 | 124 | 113 | 2 | 8 |

Schema pruning removed columns on 77 questions and removed tables only on
three. The other 48 retained their original schema. On the 80 changed
inputs, ordinary generation matched 35 references and pruned generation
matched 38, with eight gains and five losses. Excluding empty and all-NULL
matches, those counts were 30 and 31. Across the full panel, the ordinary and
schema contexts both had 44 matches after excluding weak matches.

The completed run took 3 min 35 sec in the orchestrator. The four generation
stages took about 112 seconds combined, including one vLLM model load, and
the native prefix scorer took about 10 seconds. The fixed panel had already
been prepared when the run resumed after a window-function parser fix.

[Aggregate data](results/hint-pilot-128-summary.json) · [Modal pilot](https://modal.com/apps/ansh251/main/ap-q1uos2BR4ST1BjiZwivRMQ) · [Four-prompt smoke test](https://modal.com/apps/ansh251/main/ap-4FobAFOtEAKw3rJlg5NwKE)

### Explanation

Only the pruned schema improved the raw execution count. Its two-match gain
was accompanied by two additional weak matches in the aggregate and gains
and losses across budgets. The hypothesis that removing distractors helps
is plausible on specific questions. This sample gives limited support for a
general execution improvement. The operations and skeleton prompts lost
more correct outputs than they rescued. Skeleton conditioning also had the
most length failures and the only output-cap hits. The different prompt
format may have made the task harder for this checkpoint.

### Limitations

This pilot uses one sampled answer per context and question. The panel is
from the training pool and measures privileged inference on those examples.
A match on one fixture is weaker than semantic equivalence, especially for
empty or all-NULL results.

### Follow-up and open question

The [shared-prefix check](#prefixtakeaways) measured how often
the teacher favored the student's actual tokens. The [continuation test](#continuationtakeaways)
then let it write a different ending. Neither established a reliable
recovery advantage. More seeds could test whether the small fresh-answer
gain repeats.

</details>

<a id="prefixtakeaways"></a>

<details>
<summary>Pilot · token likelihood by answer region</summary>

### Question

How do three training-only hints change the frozen checkpoint's probabilities
on the answer tokens encountered by the ordinary 50M model?

### Prediction

A pruned schema could improve the likelihood of SQL tokens when the
ordinary response uses the relevant schema. Hints supplying SQL structure
could also decrease the likelihood of sampled SQL in failures. The sign
may vary by response region and execution outcome.

### Controlled settings

The ordinary condition generates each response once. The native frozen
checkpoint scores those same IDs under the ordinary, schema, operation and
skeleton prompts. A causal forward pass uses each context's own prompt
length to index the same answer position. NLL is token-weighted in nats
at temperature 1. Results include both matched and failed ordinary rollouts.
See the [pilot protocol](#readme).

### Measured results

Each delta is hinted NLL minus ordinary NLL, in nats per token, on the
same rollout IDs. Positive values mean the frozen model assigned lower
probability to the student-emitted tokens under the hint.

| Region | Tokens | Ordinary NLL | Schema Δ | Operations Δ | Skeleton Δ |
|---|---:|---:|---:|---:|---:|
| completion | 13,481 | 0.13939 | +0.01753 | +0.01047 | +0.02866 |
| budget | 896 | 0.00002 | -0.00000 | +0.00001 | +0.00001 |
| think_open | 96 | 0.00051 | -0.00001 | +0.00009 | +0.00004 |
| thinking | 6,747 | 0.20070 | +0.01462 | +0.01532 | +0.02246 |
| think_close | 96 | 0.04167 | -0.00180 | -0.00738 | +0.00738 |
| sql_open | 128 | 0.00028 | +0.00024 | +0.00047 | +0.01388 |
| sql | 5,038 | 0.10330 | +0.02737 | +0.00760 | +0.04612 |
| sql_close | 128 | 0.00383 | -0.00071 | +0.00101 | -0.00014 |
| eos | 128 | 0.00001 | +0.00000 | -0.00000 | +0.00000 |
| whitespace | 224 | 0.00002 | +0.00000 | +0.00000 | +0.00001 |

The following breakdown groups tokens by whether the ordinary response
matched the reference on MySQL.

| Ordinary rollout outcome | SQL tokens | Ordinary SQL NLL | Schema Δ | Operations Δ | Skeleton Δ |
|---|---:|---:|---:|---:|---:|
| Matched | 1,775 | 0.06884 | -0.00040 | +0.00875 | +0.06619 |
| Failed | 3,263 | 0.12205 | +0.04247 | +0.00698 | +0.03521 |

All 128 ordinary rollouts reached EOS. All regions sum to 13,481 tokens
when the completion aggregate is excluded. The aggregate data preserves
the additional per-budget metrics and full numerical precision.

[Aggregate data](results/hint-pilot-128-summary.json) · [Modal pilot](https://modal.com/apps/ansh251/main/ap-q1uos2BR4ST1BjiZwivRMQ) · [Four-prompt smoke test](https://modal.com/apps/ansh251/main/ap-4FobAFOtEAKw3rJlg5NwKE)

### Explanation

Schema pruning raised pooled SQL NLL by 0.0274 nats per token. The increase
came from tokens in ordinary SQL failures. It was nearly flat on matches.
This is consistent with the pruned context disagreeing more with sampled
failed SQL while largely preserving its support for matched SQL. Operations
changed SQL NLL in both groups in the same direction, and the skeleton
raised NLL most on matched SQL.

Every hint also raised thinking-token NLL. Thinking contributed 6,747 of
the 13,481 positions. This makes the breakdown important if a future
distillation run averages its loss over the entire completion.

### Limitations

NLL measures the probability of the sampled tokens. It does not locate
the decision that caused a failed query or establish the quality of a
different continuation. A matching query can have valid alternatives.
Longer rollouts contribute more tokens to the aggregate.

### Follow-up and open question

The [continuation test](#continuationtakeaways) kept the first 25%,
50% or 75% of the student’s SQL. At the earliest cut the full schema
solved three of twelve prefixes at least once, compared with one for
pruning. The cuts do not identify the first incorrect token. An earlier
cut at the opening SQL tag remains untested.

</details>

<a id="schemaregressionaudit"></a>

<details>
<summary>Audit · six regressions after pruning</summary>

### Question

What happened on the six prompts where ordinary generation matched the
MySQL reference and the pruned-schema condition did not? Can the saved
prefix scores show whether pruning discourages specific mistakes?

### Prediction

We checked whether pruning removed information needed for the query and
whether the likelihood increase on failed SQL came from discouraging
individual mistakes. These are retrospective checks on the pilot.

### Controlled settings

We reused the same training references, prompt token IDs, MySQL verdicts,
and per-token NLL from the [128-prompt pilot](results/hint-pilot-128-summary.json).
No new outputs were generated for this audit. The two generation conditions
used the same per-row seeds and ran in separate batches. For the token
examples, we compared the ordinary and schema-conditioned distributions
on the identical ordinary prefix up to each listed token.

### Measured results

#### Six execution regressions

| Training row | What changed in the prompt | What happened |
|---|---|---|
| Zero 52053, hip-hop and R&B songs | Dropped `song_id` | The pruned answer grouped by genre and returned two columns instead of one total. The ordinary count matched the fixture despite a malformed genre value, `Rhip-Tesla`. |
| Zero 10239, successful campaigns | Dropped `campaign_id` | Changed the predicate from `success = TRUE` to `success = FALSE`. |
| Low 97732, rural healthcare expenditure | Dropped `id` | Selected and grouped by an extra `location` column and repeated the same disease predicate. The ordinary answer used different predicates from the reference and matched because both results were empty. |
| Medium 77855, Indigenous artwork sales | Identical prompt token IDs | Omitted `artist_community = 'Indigenous'` from the SQL even though the reasoning mentioned it. |
| Medium 3455, police stations in two states | Dropped `id` | Counted only New York and omitted California. |
| Medium 74927, revenue by region | Dropped `equipment_sales.id` and `equipment_sales.equipment_name` | Used the undefined alias `p` and qualified `sale_date` with the region-table alias. MySQL rejected the undefined alias. |

All five edited schemas still contained the tables and columns needed by the
reference. On the 80 prompts with changed token IDs, the baseline matched
35 references and the pruned condition matched 38, with eight gains and
five losses. The other 48 prompts had identical input IDs, yet 10 pairs
produced different answer IDs and one lost a match. The exact cause of that
variation was not measured. This limits attribution from the separate
generation batches.

#### Probability of selected mistaken tokens

These four ordinary failures were chosen after reading the saved answers
because the SQL mistake could be located at a specific token. Each row
reports the probability of that observed token in its own shared prefix.
The cases illustrate the kinds of signals present in the pilot.

| Ordinary prefix immediately before the token | Sampled token | Ordinary | Pruned schema |
|---|---|---:|---:|
| Vegan menu count, after `WHERE type = 'vegan' AND` | ` menu` starting the unnecessary `menu_name` predicate | 77.15% | 0.07% |
| Factory name in Brazil, after `SELECT` | ` factory` starting the unwanted `factory_id` output | 63.31% | 6.54% |
| Distinct artifacts by site, after `WITH` | ` DISTINCT` where MySQL expects a CTE definition | 40.65% | 44.36% |
| Minimum bus fare by city, after `SELECT` | ` p` starting `p.city` | 16.09% | 16.34% |

The bus query eventually used `r` as its table alias, leaving `p`
undefined. At the selected position, a valid continuation could still
declare `p`. This example separates a locally feasible token from the
inconsistent query the model ultimately wrote.

### Explanation

The changed-input regressions involve aggregation, predicate and alias
choices. We found no case where the reference became impossible because
pruning deleted one of its columns. The token scores show a stronger
correction signal for unwanted schema identifiers than for the two sampled
syntax and alias cases. Lowering a particular token's probability can
redistribute the mass to several alternatives of mixed quality.

### Limitations

One independent sample per condition cannot isolate the effect of pruning
on an individual failure. Fixture agreement can miss semantic errors, as
the two audited baseline matches illustrate. The per-token journal stores
scores of observed IDs only. It cannot reveal how probability was
redistributed across alternatives or verify whether a valid continuation is
still likely after a mistake.

### What the follow-up verified

The [fixture audit](#continuationtakeaways) reran the reference query
on each of the 80 changed schemas. All results matched, including the
five edited regressions. That rules out a changed reference result on
those fixtures. Pruning can still remove context the model finds useful.

### Open experiments

Compare full schema, table-only pruning, and column pruning on fresh paired
samples. Table-only pruning would leave the schema intact for all five
changed-input regressions, which were column-only edits. It may also lose
useful signals such as suppressing an unwanted output column. For identical
prompt IDs, reuse the ordinary output when measuring the effect of changing
the prompt. Measure repeat variability separately under each context.

For on-policy recovery, branch from the exact ordinary student prefix
immediately before the selected error and again immediately after it.
Sample suffixes under both contexts, append them to each fixed prefix,
and verify the whole query in MySQL. Track before-error correction and
after-error recovery separately. Some committed prefixes cannot be repaired
by appending SQL, so those examples principally test whether the teacher
discourages the mistake before it occurs.

[Generation takeaways](#generationtakeaways) ·
[Prefix takeaways](#prefixtakeaways) ·
[Modal pilot and journals](https://modal.com/apps/ansh251/main/ap-q1uos2BR4ST1BjiZwivRMQ)

</details>

<a id="continuationtakeaways"></a>

<details>
<summary>Recovery · eight continuations at each SQL cut</summary>

### Question

Does the same frozen 50M SFT checkpoint produce more verified SQL
continuations when it sees the pruned schema and is given the same prefix
from a failed student rollout? Did the original pruning remove anything
that its reference query needed on the fixture?

### Prediction

We expected that both conditions would recover more often at the 25% cut
than at 75%, because more of each query is fixed at the later cut. The
previous likelihood check suggested that pruning would suppress some
undesired identifiers. It was unclear whether this would improve recovery.

### Controlled settings

- Use 12 training questions from the earlier pilot, with three per thinking
  budget. Select deterministically from ordinary rollouts that failed MySQL
  verification, have one complete SQL block, and have a changed schema
  that passed the independent reference audit.
- Cut the original SQL token sequence at 25%, 50% and 75%, rounding down.
  Keep all preceding answer tokens and the SQL opening tag. The retained
  query may end midway through a SQL keyword or identifier.
- At each cut, append eight sampled suffixes under each context. Share
  per-prefix, per-draw seeds, temperature 0.8, top-p 0.95, and the remaining
  allowance from the original 768-token generation cap. This uses 576
  sampled suffixes and one GPU for inference.
- Verify the full answers against the original, unchanged MySQL fixtures.
  Score SQL matches, complete response acceptance, format, length and
  truncation. Separately count matches excluding empty or all-NULL
  results. Report both individual suffixes and prefixes with at least
  one of eight matches.
- For the column audit, build the exact saved pruned DDL on the scratch
  MySQL server, copy the original rows for the retained tables and columns,
  and execute the same unmodified reference query on both the original
  and reduced fixtures. Use the original judge's result comparison rules.

### Measured results

The column audit matched all 80 changed schemas against their originals,
including the five edited regression cases. The continuation set comprised
12 of 45 eligible student failures. The resumed run took 3 min 21 sec.

| Original SQL kept | Full schema matches | Pruned schema matches | Full schema prefixes recovered | Pruned schema prefixes recovered |
|---|---:|---:|---:|---:|
| 25% | 6/96 | 1/96 | 3/12 | 1/12 |
| 50% | 1/96 | 1/96 | 1/12 | 1/12 |
| 75% | 1/96 | 1/96 | 1/12 | 1/12 |

A prefix is recovered when at least one of eight suffixes matches. At
25%, the two extra prefixes recovered under the full schema matched only
empty or all-NULL results. Excluding these matches, both contexts
recovered the same one prompt at every cut, training row
`qwen:train:high:6451`. On its 25% prefix, the full schema matched in
four draws and the pruned schema matched in one. At 50% and 75%, both
contexts matched in one draw each. No prefix recovered only with the
pruned schema.

All 96 suffixes per condition and cut passed the format check. Length
adherence was 80/96 throughout because two prefixes already contained
thinking blocks over their budgets. No continuation reached the cap.

[Aggregate data](results/continuation-12-summary.json) ·
[Modal continuation run](https://modal.com/apps/ansh251/main/ap-asbOmzAApt7DOGUyhlrISn) ·
[Independent MySQL audit run](https://modal.com/apps/ansh251/main/ap-NfBC0LHEYYS9fjpIjlOuzW)

### Explanation

The audit directly checked whether the saved reductions prevented the
reference queries from running or changed their results on this panel.
It found no such case. The audit allows for the possibility that pruning
removes columns needed by other correct SQL formulations and cannot
establish why a particular sampled output changed. For the recovery
comparison, the raw decline with later cuts appeared only under the full
schema. Informative recovery counts were almost entirely determined by
one prompt. This run provides no positive evidence that column pruning
improves SQL recovery on already-started queries.

### Limitations

The sample intentionally focuses on failures with changed schemas and
complete SQL blocks. Fixed fractions do not identify the location of an
error. A query can contain multiple mistakes, or an early fixed prefix
can prevent correctness regardless of continuation. The eight draws for
a prefix share the same underlying task, so they are not independent
questions. Fixture equality is a weaker standard than equivalence across
different datasets.

### Follow-up and open question

The [250K training screen](#forwardkltakeaways) tested whether the
pruned teacher could improve a student despite the limited recovery seen
here. That training experiment did not identify the first wrong token.

If the next question is whether a teacher hint helps before the student
commits to a SQL structure, compare full schema, table-only pruning, and
column pruning at the opening SQL tag on fresh failures. The present run
tested only cuts inside the query.

</details>

<a id="forwardkltakeaways"></a>

<details>
<summary>Short 250K screen</summary>

### Question

Can the 50M SFT checkpoint improve its plain-prompt SQL execution accuracy
by learning from a frozen copy that sees a pruned schema while scoring the
student's fresh rollouts?

### Prediction

The earlier continuation comparison gave limited evidence that pruning
would help a teacher recover an already-started answer. We expected a
training signal on changed prompts, with an uncertain effect on held-out
SQL accuracy. A small KL loss alone would not settle the question.

### Controlled settings

- Initialize both native models from
  `qwen-filtered-high-token-share-8m-20261215-v1`. Keep the teacher frozen.
  The baseline uses the same starting checkpoint and original evaluation
  inputs, with the same MySQL verifier and decoding settings.
- Draw from existing training-only, reference-linked SQL questions. Retain
  up to 256 prompts per budget on which the table-and-column pruning rule
  changes the schema. Each screen update draws 16 prompts per budget.
- Copy the current student weights into a cached decoder before each
  update. Sample one answer per ordinary prompt with temperature 0.8 and
  top-p 0.95, keeping the emitted EOS or a 768-token response at the cap.
  Include failed and malformed rollouts. The teacher gets only the
  pruned-schema prompt and the same answer IDs.
- Use forward KL over the full shared vocabulary at each assistant
  position. Include reasoning, SQL, tags, and any generated EOS. Exclude
  prompt IDs and padding. Normalize over all scored response positions
  in the update. Use Muon with peak LR 0.0003, 3% input-token warmup,
  cosine decay, and gradient clipping at 1.0.
- Check two updates on one A10 before the 250,000-student-input-token
  screen. Check the saved loss history and chart data in W&B. The screen
  stops at the first complete update that meets the input-token target.
  Student generation at evaluation uses the full schema and no hint.
- Measure exact MySQL result matches, format, length, and truncation on the
  existing 3,061-example held-out nonzero-budget panel and separate
  576-example zero-budget panel.

### Measured results

The two-update smoke run consumed 6,170 student input tokens and peaked
at 2.36 GiB allocated on the A10. Both gradients were finite, student
weights changed, and teacher gradients were absent. The W&B API returned
both loss observations and a two-row chart table. The saved chart values
match the training history. The screen finished at 255,016 student input tokens across 22 updates.
Training took 5 min 20 sec on one A10 and peaked at 4.36 GiB allocated.
Three training rollouts reached the cap. W&B verification found all 22
reported loss observations and all 22 chart rows. Total orchestration
time, including the full evaluation, was about 20 min 25 sec.

| Panel | Baseline SQL | Trained SQL | Change | Baseline format | Trained format | Baseline length | Trained length |
|---|---:|---:|---:|---:|---:|---:|---:|
| main | 1,869/3,061 | 1,904/3,061 | +1.14 pp | 3,031 | 3,032 | 2,824 | 2,836 |
| low | 967/1,343 | 970/1,343 | +0.22 pp | 1,338 | 1,337 | 1,244 | 1,260 |
| medium | 566/973 | 575/973 | +0.92 pp | 965 | 966 | 852 | 847 |
| high | 336/745 | 359/745 | +3.09 pp | 728 | 729 | 728 | 729 |
| zero | 324/576 | 335/576 | +1.91 pp | 572 | 575 | 572 | 575 |

[Screen measurements](results/forward-kl-screen.json) ·
[Modal screen and evaluation](https://modal.com/apps/ansh251/main/ap-xLbhy8hPd7HKh1hlf3vQZM) ·
[Screen run in W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sequential-behavioral-forgetting/runs/d9197321c07cbdb711b7ae82)

[Smoke measurements](results/forward-kl-smoke.json) ·
[Smoke run in W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sequential-behavioral-forgetting/runs/5892a3f4fdf5c8060b65b5c8)

#### Training history

![Forward KL, learning rate, gradient norm and capped rollouts](plots/training-250k.png)

Each point uses the saved update history. KL is averaged over assistant
tokens in the current batch. The darker curve averages five consecutive
updates. The first learning rate is sampled at the end of the first batch.

#### Held-out comparison

![Accuracy change by budget for the two KL runs and verified cross-entropy](plots/accuracy.png)

Each bar is a separate run endpoint. The main panel combines low, medium
and high budgets. The [verified cross-entropy run](../03_off_policy_self_distillation/Takeaways.md#fixedcrossentropytakeaways)
reached 63.38% on the same main panel. The figures are local PNGs.
Rebuild them from saved JSON using
`uv run --no-project --with matplotlib==3.10.8 python plot_training.py`
from this directory.

### Explanation

The checkpoint gained 35 MySQL matches on the main panel, including
23 in the high-budget subset, and 11 more on the separate zero-budget
subset. Format stayed nearly unchanged and length adherence increased
by 12 on the main panel, though medium-budget length adherence fell by
five. The gain is consistent with the student learning from useful
teacher differences at some visited positions, even though the frozen
teacher rarely recovered from fixed wrong prefixes. This experiment
leaves open which positions or teacher changes contributed to the gain.
The first and final KL values were 0.0280 and 0.0219 on different
student rollouts. Both loss values describe their respective training batches.

### Limitations

The 250,000-token screen is shorter than the earlier 2M-token runs. It
uses one seed. The gain is relative to the starting checkpoint and
leaves open whether pruning contributed more than another form of
continued training. This experiment tests one pruning rule and one loss
direction. Fixture agreement is weaker than equivalence on all data.

### Follow-up and open question

The [2M comparison](#fullforwardkltakeaways) restarted from SFT
and kept the 1,024-question pool. The [wider run](#widetakeaways)
removed that cap. Neither repeated the short run’s gain. A repeat of the
250K schedule across seeds would test its stability.

</details>

<a id="fullforwardkltakeaways"></a>

<details>
<summary>Historical 2M run · repeated questions</summary>

The pilot cap of 256 questions per budget carried into this run. Use the
[wider run](#widetakeaways) for the full-pool sampling comparison.
This record explains why we investigated repeated prompts.

### Question

Does the held-out gain from the 250K-token screen persist when the same
pruned-schema forward KL recipe trains for 2M student input tokens?

### Prediction

The [short screen](#forwardkltakeaways) gained 35 matches on the main
held-out panel. We expect some gain could persist, with uncertainty about
whether more updates improve or erode it.

### Controlled settings

Start both models from the original 50M SFT checkpoint. Keep the frozen
pruned-schema teacher, full-schema student prompts, prompt pool, sampling
settings, forward KL, and seed from the short screen. Set the warmup
and cosine schedule for 2M student input tokens from the start. End at
the first complete update that meets the token target. Run one A10 for
training and reuse the full held-out greedy MySQL evaluation for the
starting and trained checkpoints.

### Measured results

The run finished at 2,001,369 student input tokens and 172 updates.
Training took 46 min 28 sec on one A10 and peaked at 4.31 GiB allocated.
W&B verified 172 scalar observations and 172 forward KL chart rows.
Forty training rollouts reached the generation cap.

| Held-out panel | Initial checkpoint | 250K screen | 2M run | 2M change vs. initial |
|---|---:|---:|---:|---:|
| Main, 3,061 prompts | 1,869 (61.06%) | 1,904 (62.20%) | 1,834 (59.92%) | −1.14 pp |
| Low, 1,343 prompts | 967 | 970 | 934 | −2.46 pp |
| Medium, 973 prompts | 566 | 575 | 558 | −0.82 pp |
| High, 745 prompts | 336 | 359 | 342 | +0.81 pp |
| Zero, 576 prompts | 324 (56.25%) | 335 (58.16%) | 337 (58.51%) | +2.26 pp |

The 2M run gained 198 and lost 233 SQL matches on the main panel.
On the separate zero panel, it gained 38 matches and lost 25. Main-panel
format passes were unchanged at 3,031. Length passes rose from 2,824
to 2,836. Zero-budget format and length passes each moved from 572 to 573.

[Aggregate results](results/forward-kl-2m.json) ·
[250K screen comparison](results/forward-kl-screen.json)

[Modal run](https://modal.com/apps/ansh251/main/ap-GgRQvyowsSeMWOjExQoiSc) ·
[W&B history](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sequential-behavioral-forgetting/runs/d1ba25881dca38bfae5dc4ac)

#### Training history

![Forward KL, learning rate, gradient norm and capped rollouts](plots/training-2m.png)

Each point uses the saved update history. KL is averaged over assistant
tokens in the current batch. The darker curve averages five consecutive
updates. The first learning rate is sampled at the end of the first batch.

#### Held-out comparison

![Accuracy change by budget for the two KL runs and verified cross-entropy](plots/accuracy.png)

Each bar is a separate run endpoint. The main panel combines low, medium
and high budgets. The [verified cross-entropy run](../03_off_policy_self_distillation/Takeaways.md#fixedcrossentropytakeaways)
reached 63.38% on the same main panel. The figures are local PNGs.
Rebuild them from saved JSON using
`uv run --no-project --with matplotlib==3.10.8 python plot_training.py`
from this directory.

### Explanation

The 250K gain on the main panel did not persist at 2M. Low budget
accounted for 33 of the 35 net lost matches versus the initial checkpoint.
Zero and high budget gained matches versus initialization, although the
high-budget gain was smaller than in the short screen. Main-panel format
was flat and length adherence improved overall, so either metric alone
would have missed the SQL regression.

The two runs used the same prompt pool and the same initialization. The
2M target stretched the learning-rate schedule and exposed the student to
more passes through the fixed prompt pool, with fresh rollouts each time.
The endpoint comparison leaves open which contributed to the regression.

#### What the training curve tells us

The prompt limit of 256 per budget in [the trainer](on_policy_self_distillation/train.py) applied
to both runs. A pass through all 1,024 prompts took 16 updates. The long
run drew 11,008 fresh responses over 10.75 passes, compared with 1,408
responses over 1.375 passes in the screen. The verified cross-entropy
run used 12,068 distinct examples. The 2M comparison mixes changes in
prompt diversity, answer verification, batch size and objective.

Mean training KL fell from 0.0276 in the first pass to 0.0064 in the
tenth. The model became better at following the teacher on its own
sampled histories. The teacher had little measured advantage in the
[continuation test](#continuationtakeaways). Matching that teacher
more closely can reward mistakes the models share. The current histories
cannot tell us whether teacher errors or repeated exposure mattered more.

At update 22, both runs had processed about 255K tokens. The long run
used a learning rate of 0.0002934, almost ten times the short run's
0.0000300. There is no held-out SQL observation at that point in the
long run. The different endpoints alone cannot establish a peak followed
by a fall within that run.

Update 169 had the only gradient norm above 1.0. Its pre-clipping norm
was 5.14, with two capped rollouts and KL of 0.0313. Clipping limited
the gradient norm to 1.0. We have no accuracy measurements immediately
before and after that update to attribute a score change to it.

### Limitations

This run uses one seed and the same prompt pool as the 250K screen.
The comparison with the original checkpoint measures the effect of the
training recipe as a whole. Fixture agreement measures behavior on the
held-out data.

### Follow-up and open question

The [paired audit](#regressiontakeaways) attributed 33 of 35 net
losses to low-budget prompts. The [coverage audit](#coveragetakeaways)
found 11,008 draws from just 1,024 questions. The [wider run](#widetakeaways)
regained 12 matches, leaving it 23 below SFT. The [fixed-prefix probe](#probetakeaways)
found lower held-out KL in both 2M runs.

Only endpoints were available. Matched evaluations at intermediate
checkpoints would be needed to tell when accuracy changed.

</details>

<a id="regressiontakeaways"></a>

<details>
<summary>Paired gains and losses by SQL component</summary>

### Question and prediction

If broken formatting explains the 2M drop, most newly wrong outputs should
be missing SQL. If the problem is semantic, many will run and return wrong rows.

### Controlled settings and measured results

[Pair each greedy evaluation](on_policy_self_distillation/diagnostics.py) with the same initial SFT
example ID. A gain means wrong to correct under the MySQL judge. A loss
means correct to wrong. Each column compares an independent run to SFT.

| Budget | 250K gains / losses | 2M gains / losses | 2M net |
|---|---:|---:|---:|
| Low | 67 / 64 | 70 / 103 | −33 |
| Medium | 62 / 53 | 63 / 71 | −8 |
| High | 57 / 34 | 65 / 59 | +6 |
| Zero, separate panel | 29 / 18 | 38 / 25 | +13 |

![Fixed prefix KL and paired changes](plots/diagnostics.png)

### Explanation and limitations

Low accounts for 33 of the 35 net lost main-panel matches. Among its 103
losses, 63 queries ran with wrong results, 33 failed execution and seven
had no SQL. Among the 70 gains, 56 previously ran with wrong results and
14 failed execution. Formatting alone cannot explain the drop.

| SQL component changed | Low losses | Low gains |
|---|---:|---:|
| Selected expressions | 52/103 | 33/70 |
| WHERE | 47/103 | 42/70 |
| Aggregate | 32/103 | 19/70 |
| GROUP BY | 24/103 | 17/70 |
| JOIN | 5/103 | 1/70 |

Structural changes overlap and can include aliases. Parsing failed for
11 losses and two gains. Similar selected-expression rates on both sides
give little reason to target that component alone. A changed expression
does not identify the first mistaken token.

### Follow-up and open question

In the [wider run](#widetakeaways), the low-budget deficit shrank
from 33 to five matches. High moved from six above SFT to sixteen below.
Across the main panel, newly failing executions outweighed repaired
execution failures by 39. Grouping MySQL error messages would help
distinguish invalid identifiers from syntax problems.

</details>

<a id="probetakeaways"></a>

<details>
<summary>Fixed-prefix KL on training and held-out prompts</summary>

### Question and prediction

If the student only memorized the small panel, held-out forward KL might
stay flat or rise as training KL falls.

### Controlled settings

[Probe code](on_policy_self_distillation/probe.py) fixes 128 training and 128 held-out prompts,
32 per budget per split, with changed schemas. Replay identical SFT answer
tokens at each checkpoint, including mistakes. For each token, compare the
frozen pruned teacher and full-schema student on the same preceding answer
tokens. Sum full-distribution forward KL and divide by answer token count.
Training uses archived first attempts and validation uses greedy outputs.

### Measured results

| Student | Original training panel KL | Held-out KL | Main accuracy |
|---|---:|---:|---:|
| Initial SFT | 0.02378 | 0.02995 | 61.06% |
| 250K screen | 0.01763 | 0.02488 | 62.20% |
| Capped 2M | 0.00790 | 0.02066 | 59.92% |
| Wide 2M | 0.01543 | 0.01967 | 60.31% |

The training column always uses the original capped panel. Wide training may never have visited those particular IDs.

![Fixed-prefix KL and paired accuracy changes](plots/diagnostics.png)

[Probe IDs and token counts](results/sqlgen-probe.json) · [Full accuracy and training plots](#fullforwardkltakeaways)

### Explanation and limitations

For capped 2M, KL fell about 67% on training and 31% on held-out prefixes. The student
learned some teacher behavior beyond seen prompts. Better imitation still
coincided with fewer correct queries. The teacher can favor a wrong answer,
and small probability changes can change the entire greedy continuation.
These measurements cannot distinguish those explanations. The decoding
difference confounds the absolute train–validation gap. The 250K and 2M schedules
were separate runs, so these endpoints cannot locate when accuracy peaked.

### Next experiment

The [wider run](#widetakeaways) had the lowest held-out KL but still trailed SFT. Inspect its execution errors next.
Select checkpoints by held-out execution accuracy even when KL keeps falling.

</details>

<a id="coveragetakeaways"></a>

<details>
<summary>Coverage across all experiments</summary>

### Question and prediction

Did any full distillation run train on every SQL question? A token limit can
stop a run before the sampler finishes its first pass. Repeated attempts on
one question can also make generation counts look deceptively large.

### Controlled settings

Count SQL source IDs once across budgets. The published train split has
39,755 sources and 79,413 rows (39,754 zero, 13,341 low, 13,208 medium,
13,110 high). [Audit code](on_policy_self_distillation/diagnostics.py) replays the deterministic
samplers and checks recorded budget counts where available.
[Saved counts and paired outcomes](results/sqlgen-coverage.json) cover the main runs.

### Measured results

| Training run | Draws including repeats | Distinct SQL questions |
|---|---:|---:|
| Qwen common teacher off-policy 2M | 10,356 | 9,824 |
| Qwen on-policy forward 2M | 12,304 | 11,548 |
| Qwen on-policy reverse 2M | 12,848 | 12,029 |
| Verified cross-entropy 2M | 12,068 | 12,068 |
| Verified fixed forward KL 2M | 12,068 | 12,068 |
| Wider pruned on-policy forward KL 2M | 10,944 | 10,944 |

The [pass@3 collector](../03_off_policy_self_distillation/Takeaways.md#fixedforwardtakeaways)
selected 32,768 candidates, then attempted 22,528 before crossing its
2.1M verified-token target. Across 45,704 generations, attempts one,
two and three added 9,865, 2,150 and 1,035 verified answers. That left
13,050 answers containing 2,162,404 input tokens. Both fixed runs stopped
at 2,000,097 tokens, leaving 982 verified answers unused per run.

### Explanation and limitations

The on-policy screen capped changed prompts at 256 per budget. Keeping that
cap for the matched 2M comparison gave 10.75 draws per question on average.
The cap was a design choice. Neither KL nor GPU memory requires it.
The Qwen four-budget sampler could draw from the full pool. Its token limit
still restricted coverage. Counts are per stage, so adding rows would
double-count questions shared across stages. Smoke tests and hint evaluations
are separate from training runs.

### Historical checks and restricted pools

The early Qwen run and GOLD used different data mixtures. The 250K
screens used smaller token budgets. The first 2M pruned run retained
the pilot cap. These counts explain coverage only.

| Historical run | Draws including repeats | Distinct SQL questions |
|---|---:|---:|
| Original Qwen off-policy 2M | 6,304 including 81 abstentions | 6,093 |
| GOLD D2 2M | 8,964 including 105 abstentions | 8,612 |
| Qwen common teacher off-policy 250K | 1,293 | 1,283 |
| Qwen on-policy forward 250K | 1,480 | 1,465 |
| Qwen on-policy reverse 250K | 1,615 | 1,599 |
| Pruned on-policy forward KL 250K | 1,408 | 1,024 |
| Pruned on-policy forward KL 2M | 11,008 | 1,024 |

The [original Qwen replay](https://modal.com/apps/ansh251/main/ap-LFJM9T0ybiJZEcXYFu4mqo) reproduced the logged 2,000,016 tokens. The tokenizer emitted a regex warning. The count is reconstructed from sampler order, without an example-level training log.

### Next experiment

[Results after removing the screen cap](#widetakeaways) include both eligible and
visited counts. A full pass over all questions would require a different token
budget and an explicit choice for cases where pruning leaves the prompt unchanged.

</details>

<a id="benchmarktakeaways"></a>

<details>
<summary>A10 and H100 throughput and cost</summary>

### Question and prediction

Can a faster GPU reduce both time and cost? At [Modal list prices](https://modal.com/pricing)
of $0.000275/s for A10 and $0.001192/s for H100, the H100 needs 4.33×
the throughput to break even on GPU charges.

### Controlled settings and measured results

[Benchmark](on_policy_self_distillation/benchmark.py) ran three optimizer updates on the same 192
prompts, from the same 50M SFT weights, with 16 rows per budget per update.
[Raw timers](results/sqlgen-timing.json) include generation and optimization in
each update. Divide the final cumulative input count by summed update time.

| GPU | Update time | Input tokens/s | Answer tokens/s | GPU cost per million input tokens |
|---|---:|---:|---:|---:|
| A10 | 71.14 s | 509 | 303 | $0.54 |
| H100 | 45.69 s | 768 | 448 | $1.55 |

### Explanation and limitations

H100 was 1.51× faster at 2.87× the GPU cost per token. Both are viable
depending on the priority. Rollouts took 95% and 92% of update time.
A10 generated 21,542 answer tokens with two capped outputs. H100 generated
20,447 with none. Long outputs slow the entire batch. One short trial cannot
predict a full run reliably. Estimates exclude setup, checkpoint writes,
evaluation, CPU and memory. The earlier full A10 run averaged 718 input
tokens/s including training overhead, illustrating the sampling variability.

### Next experiment

The [wider run](#widetakeaways) used the A10. Before paying for a larger GPU,
benchmark length-bucketed decoding on the same prompts and fixed lengths.

</details>

<a id="protocol"></a>

<details>
<summary>Hint pilot protocol and reproduction commands</summary>

The default panel has 32 training examples per budget, with distinct source
families across all 128 rows. Selection uses the existing training-reference
join and deterministic seed. The hashes in the summary identify the ordinary
panel and each teacher input panel. The checkpoint is
`qwen-filtered-high-token-share-8m-20261215-v1`.

| Context | Model input |
|---|---|
| Ordinary | Original budget, schema, and question |
| Schema | Same prompt with tables and, where safely resolved, columns pruned using the reference query |
| Operations | Original prompt plus a list of SQL clauses and operations found in the reference |
| Skeleton | Original prompt plus the parsed query shape with identifiers and literals masked |

The schema variant preserves the ordinary schema when it cannot safely
identify the relevant tables. The coverage counters distinguish those cases
from successfully pruned or already relevant inputs. All conditions retain
the original database fixtures for execution checks.

### Measurements

Independent generation uses one seeded sample per prompt and condition at
temperature 0.8 and top-p 0.95, with a 768-token cap. The comparison uses
MySQL result matches, gains and losses relative to the ordinary condition,
format and length adherence, truncation, and joint acceptance. Empty and
all-NULL matches are also counted.

Shared-prefix scoring uses only the 128 ordinary responses. Each response
is appended as the same token IDs under the four separate prompts. At
response position (t), the native checkpoint scores the generated ID
given its corresponding prompt and response IDs before (t). NLL uses the
full vocabulary at temperature 1. A negative change means the hint increased
the probability of what the student actually emitted. It can increase
probability on matching or failing responses. A fixture-level match or
failure cannot establish the correctness of individual tokens or reasoning.

The report includes token counts, NLL and paired deltas in nats for budget
markers, think and SQL tags, thinking content, SQL content, EOS, outside
whitespace, other text, and the entire completion. It also breaks out the
ordinary rollout's budget and MySQL match status. For example, the NLL on
SQL tokens from failing rollouts includes every recognized SQL token in
those rollouts, including potentially valid fragments. Longer responses
contribute more tokens. Open blocks that reach the output cap still contribute
their observed tokens.

### Reproduce the hint pilot on Modal

Use the repository's locked local environment with Modal configured. The
existing Modal inference image uses Python 3.12, vLLM 0.11.0 and Transformers
4.56.2. Native scoring and MySQL verification reuse the repository's Modal
images and volume. One A10 runs at a time and the MySQL work runs on CPU.

```bash
python -m modal run -m SFT.distillation.on_policy_self_distillation.pilot \
  --label on-policy-hints-128-v1 --per-budget 32 \
  --output /tmp/sqlgen-on-policy-hints-128.json
```

Use `--per-budget 1` and a different label for a bounded end-to-end check.
Keep the same label when resuming the same settings and use a fresh label
when changing them. The volume keeps input manifests, each generation and
MySQL journal, per-token NLL grouped by response region, and the summary under
`/vol/sft/distillation/self_distillation/` using the label and its suffixed
teacher variants.

</details>

<details>
<summary>Historical checkpoint comparison including the 250K screen and restricted pool</summary>

![All checkpoints](plots/checkpoint-accuracy.png)

</details>
