# Can a 50M SQL model teach itself with a better prompt?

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

![Changes to fresh answers and recovery of failed SQL](teacher-checks.png)

**Fresh answers, left.** The ordinary prompt solved 56 questions. Keeping
relevant tables and columns fixed eight answers and broke six, for 58
correct. Listing SQL operations produced 53 correct. Masking names and
values in a query skeleton produced 46. Only pruning advanced to training.
A two-question lead on a small sampled panel gives weak evidence of an
advantage. [Generation results](GenerationTakeaways.md) · [Six regressions](SchemaRegressionAudit.md)

**Partly written answers, right.** We selected 12 failed answers with
usable SQL, kept the preceding response and a fraction of its SQL tokens,
then sampled eight endings per condition. At 25%, the full schema solved
three questions at least once, versus one with pruning. Later cuts tied.
A cut can fall before or after the first error. Some retained text may
already rule out any correct ending. [Continuation method](ContinuationTakeaways.md)

## 2. How can two different prompts share a prefix?

Only the student generates an answer during on-policy training. For each
next-token prediction, both models see exactly the same answer so far.

```text
Student   full schema   + question + budget  │ same student answer so far → student probabilities
Teacher   pruned schema + question + budget  │ same student answer so far → teacher probabilities
```

The diagram groups the input fields schematically. The two prompts can
have different lengths. The [loss code](../self_distillation/fixed_run.py)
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
which distribution weights the loss. The earlier [NLL check](PrefixTakeaways.md)
measured surprise at the one token the student actually wrote. KL compares
all possible next tokens. Neither score tells us whether a query executes.

## 3. Did closer agreement produce more correct SQL?

![Greedy execution accuracy by checkpoint](checkpoint-accuracy.png)

Every point uses the ordinary prompt and the same greedy evaluation.
The main panel includes low, medium and high budgets. We report the
576 zero-budget questions separately. A match on one database can miss
semantic errors, particularly if both queries return empty results.

- [250K screen](ForwardKLTakeaways.md) gained 35 matches. The
  [capped 2M run](FullForwardKLTakeaways.md) lost 35. They started from
  SFT with separate learning-rate schedules. We cannot locate a peak or
  infer a decline within a single run from these endpoints.
- [Wider 2M run](WideTakeaways.md) replaced 11,008 draws from 1,024
  questions with 10,944 distinct questions. It regained 12 matches overall.
  Low gained 28, medium gained six and high lost 22 relative to capped 2M.
  The 2M budget counts student prompt and answer tokens. The [coverage
  audit](CoverageTakeaways.md) separates eligible questions from draws.
- [Fixed-data comparison](../self_distillation/FixedCrossEntropyTakeaways.md)
  trained on the same 12,068 verified responses in both runs. Forward KL
  used a reference-conditioned teacher. Cross-entropy rewarded the actual
  verified tokens. Their difference combines the target and teacher context.
  The on-policy runs also changed how answers were collected.

## 4. What did the student learn?

![Fixed-prefix KL and changes in correct answers per budget](diagnostics.png)

We replayed the same archived answers at every checkpoint. The wider run
reduced held-out KL from 0.02995 to 0.01967 nats per token, about 34%.
It still lost 23 matches versus SFT. The left panel measures imitation
on 128 held-out and 128 original training prompts. The right counts gains
minus losses on the larger evaluation. The wider run may never have seen
some original training prompts. [Probe details](ProbeTakeaways.md)

![Wide run per-update loss, learning rate, gradient norm and generation cap hits](training-wide.png)

The thin lines show individual updates and the heavy lines average five
updates. The loss here follows fresh student answers, so the questions and
prefixes change. Use the fixed probe above for comparisons across models.

The [paired results](WideTakeaways.md) narrow the next question. In the
wider run, execution failures cost 39 net matches, runnable wrong results
improved by 16 and missing SQL broke even. These counts classify the
incorrect side of each changed answer. They do not establish why it failed.

## 5. What would distinguish a weak teacher from limited student capacity?

A small teacher advantage and weak recovery make teacher quality a plausible
bottleneck. The verified-token gain shows the student can learn more with
different supervision. One seed and three hint designs cannot establish a
capacity ceiling. We also lack a full-panel teacher comparison.

**Proposed next test, unrun.** First group the execution errors by MySQL
message. Then take a fixed training sample and generate three independent
answers per ordinary prompt. Measure first-try success, success within
three tries and the fraction with both a passing and failing answer.
Check empty-result matches separately. Use this as a low-cost screen
before another training run.

If retries often succeed, test **iterative verified self-training**.
Refresh the passing answers from the current student between short rounds.
Keep the original fixed verified cross-entropy run as the baseline, match
the 2M input budget and record the additional generation cost. Compare
held-out execution by budget and monitor execution failures. If retries
rarely rescue failures, inspect the missing SQL skills before spending
more on repeated sampling. No extra teacher API is needed.

## Rebuild the plots offline

From this folder, run `python plot_training.py` with Python 3.13 and
Matplotlib 3.10.8. It reads the saved JSON summaries here and the sibling
fixed cross-entropy results. No Modal or W&B access is required.

## Panel and teacher contexts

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

## Measurements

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

## Reproduce the hint pilot on Modal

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

## Coverage and diagnostics

- [Dataset coverage by run](CoverageTakeaways.md)
- [A · Paired SQL regressions](RegressionTakeaways.md)
- [B · Fixed-prefix training and validation KL](ProbeTakeaways.md)
- [C · Wider training pool](WideTakeaways.md)
- [A10 and H100 throughput and cost](BenchmarkTakeaways.md)
