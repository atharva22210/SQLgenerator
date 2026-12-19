# Recovering SQL from shared student prefixes

## Question

Does the same frozen 50M SFT checkpoint produce more verified SQL
continuations when it sees the pruned schema and is given the same prefix
from a failed student rollout? Did the original pruning remove anything
that its reference query needed on the fixture?

## Prediction

We expected that both conditions would recover more often at the 25% cut
than at 75%, because more of each query is fixed at the later cut. The
previous likelihood check suggested that pruning would suppress some
undesired identifiers. It was unclear whether this would improve recovery.

## Controlled settings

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

## Measured results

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

[Aggregate data](continuation-12-summary.json) ·
[Modal continuation run](https://modal.com/apps/ansh251/main/ap-asbOmzAApt7DOGUyhlrISn) ·
[Independent MySQL audit run](https://modal.com/apps/ansh251/main/ap-NfBC0LHEYYS9fjpIjlOuzW)

## Explanation

The audit directly checked whether the saved reductions prevented the
reference queries from running or changed their results on this panel.
It found no such case. The audit allows for the possibility that pruning
removes columns needed by other correct SQL formulations and cannot
establish why a particular sampled output changed. For the recovery
comparison, the raw decline with later cuts appeared only under the full
schema. Informative recovery counts were almost entirely determined by
one prompt. This run provides no positive evidence that column pruning
improves SQL recovery on already-started queries.

## Limitations

The sample intentionally focuses on failures with changed schemas and
complete SQL blocks. Fixed fractions do not identify the location of an
error. A query can contain multiple mistakes, or an early fixed prefix
can prevent correctness regardless of continuation. The eight draws for
a prefix share the same underlying task, so they are not independent
questions. Fixture equality is a weaker standard than equivalence across
different datasets.

## Follow-up and open question

The [250K training screen](ForwardKLTakeaways.md) tested whether the
pruned teacher could improve a student despite the limited recovery seen
here. That training experiment did not identify the first wrong token.

If the next question is whether a teacher hint helps before the student
commits to a SQL structure, compare full schema, table-only pruning, and
column pruning at the opening SQL tag on fresh failures. The present run
tested only cuts inside the query.
