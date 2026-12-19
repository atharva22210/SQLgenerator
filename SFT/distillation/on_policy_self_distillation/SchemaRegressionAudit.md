# Pruned-schema regression audit

## Question

What happened on the six prompts where ordinary generation matched the
MySQL reference and the pruned-schema condition did not? Can the saved
prefix scores show whether pruning discourages specific mistakes?

## Prediction

We checked whether pruning removed information needed for the query and
whether the likelihood increase on failed SQL came from discouraging
individual mistakes. These are retrospective checks on the pilot.

## Controlled settings

We reused the same training references, prompt token IDs, MySQL verdicts,
and per-token NLL from the [128-prompt pilot](hint-pilot-128-summary.json).
No new outputs were generated for this audit. The two generation conditions
used the same per-row seeds and ran in separate batches. For the token
examples, we compared the ordinary and schema-conditioned distributions
on the identical ordinary prefix up to each listed token.

## Measured results

### Six execution regressions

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

### Probability of selected mistaken tokens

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

## Explanation

The changed-input regressions involve aggregation, predicate and alias
choices. We found no case where the reference became impossible because
pruning deleted one of its columns. The token scores show a stronger
correction signal for unwanted schema identifiers than for the two sampled
syntax and alias cases. Lowering a particular token's probability can
redistribute the mass to several alternatives of mixed quality.

## Limitations

One independent sample per condition cannot isolate the effect of pruning
on an individual failure. Fixture agreement can miss semantic errors, as
the two audited baseline matches illustrate. The per-token journal stores
scores of observed IDs only. It cannot reveal how probability was
redistributed across alternatives or verify whether a valid continuation is
still likely after a mistake.

## What the follow-up verified

The [fixture audit](ContinuationTakeaways.md) reran the reference query
on each of the 80 changed schemas. All results matched, including the
five edited regressions. That rules out a changed reference result on
those fixtures. Pruning can still remove context the model finds useful.

## Open experiments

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

[Generation takeaways](GenerationTakeaways.md) ·
[Prefix takeaways](PrefixTakeaways.md) ·
[Modal pilot and journals](https://modal.com/apps/ansh251/main/ap-q1uos2BR4ST1BjiZwivRMQ)
