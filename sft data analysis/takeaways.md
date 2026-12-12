# SQL SFT target audit: 1,000 questions

Completed 2026-12-12. **All 1,000 targets run on MySQL, but 136 (13.6%) have clear question–SQL logic mismatches in this review.** Another 149 (14.9%) are ambiguous or lack sufficient context. This is material semantic noise; execution success alone does not validate the training labels.

## Question

Do our normal SQL SFT targets compile and answer their questions, and what kinds of errors should cleaning address? Reasoning length/adherence, reasoning correctness, and abstention examples are outside this audit. No training examples were modified or dropped.

## Prediction and prior evidence

The retained corpus had passed a previous SQL execution filter. A separate static check found all 44,297 retained targets parsable as MySQL. That suggested a high execution pass rate, but said nothing about question correctness. No numeric semantic-error prediction was recorded before this audit.

## Controlled settings and method

- Population: 44,297 retained distinct question IDs from the 45,000-row candidate pool; 39,759 train and 4,538 validation IDs. The 703 excluded IDs were not eligible.
- Sample: 1,000 distinct questions, 897 train and 103 validation, covering 100 domains. Proportional sampling across split × SQL complexity (14 strata), with largest-remainder allocation and stable-hash selection using seed `sql-target-audit-20261212`. Frozen IDs, weights, and complete sampled records are in `sample.json`; exact stratum quotas are in `sample_manifest.json`.
- Sampling unit is a source question, not each repeated thinking-budget response variant. Findings can affect every variant that uses that target.
- Every sampled question/SQL pair received one in-session assistant model screening. All 296 candidate flags were revisited with the supplied schema/fixture. Of those flags, 11 were resolved by context, 149 remained ambiguous, and 136 were retained as clear mismatches. The other 704 pairs had no initial flag. This is model review, not independent human adjudication.
- Logic was assessed against question and schema intent, including valid counterexamples. A query can match a tiny current fixture accidentally and still fail the requested grouping, filter, or counting rule. Missing information or debatable wording was generally kept in the ambiguous category.
- Execution: untouched original CREATE/INSERT statements and target SQL on temporary MySQL **8.4.13**, mode `ANSI_QUOTES,ONLY_FULL_GROUP_BY,STRICT_TRANS_TABLES,NO_ENGINE_SUBSTITUTION`. Each example used a fresh scratch database; targets ran in read-only transactions, with a 5-second query limit.
- The stored Aiven hostname failed DNS before executing any queries. The successful audit used a separate temporary Modal CPU container with its own MySQL server; it did not touch the hosted service or change Modal secrets.
- 38 additional target/reference comparisons ran: 30 on original fixtures and 8 on small counterexample extensions. These reference queries were written during this review; they are supporting evidence, not an independent gold oracle. All 76 target/reference statements executed successfully.
- Source files: `artifacts/sft_tokenization/sft-prep-20261206-v1/prepared/mysql-candidates.parquet` and `artifacts/sft_tokenization/domain-v2-audit/task-assignments.parquet` in the project workspace. Code baseline: `7c7001d` from freshly fetched main. Dataset revision is retained per row.

## Measured results

| Check or verdict | Questions | Share |
| --- | ---: | ---: |
| MySQL compilation and execution pass | 1,000 | 100.0% |
| MySQL fixture, compilation, or execution failures | 0 | 0.0% |
| Clear question–SQL logic mismatch | 136 | 13.6% |
| Ambiguous wording or insufficient context | 149 | 14.9% |
| No issue identified | 715 | 71.5% |

The three semantic verdict rows sum to 1,000. **Do not call all 285 flagged questions wrong:** only 136 have a clear mismatch under the review criteria. Conversely, “no issue identified” does not certify the other 715 as correct. Population-weighted estimates are **13.65% clear**, **14.88% ambiguous**, **71.47% no issue identified**; the near-equality to raw percentages follows from proportional sampling.

Zero execution failures in 1,000 does not prove none exist elsewhere. A rough rule-of-three upper bound is 0.3% for the execution failure rate under comparable sampling/server conditions. It does not constrain semantic errors. Semantic verdicts have reviewer uncertainty beyond sampling uncertainty.

### Main error types

Each clear mismatch has one primary category, so counts are not duplicated. Some questions have multiple defects.

| Primary category | Questions | Share of all 1,000 |
| --- | ---: | ---: |
| Filters, Boolean logic, dates | 45 | 4.5% |
| Wrong quantity, aggregate, or formula | 39 | 3.9% |
| Grouping or requested output missing | 20 | 2.0% |
| Join duplication or subquery correlation | 18 | 1.8% |
| Ranking, top-k, or extrema | 14 | 1.4% |

### By SQL complexity

| Complexity | Sample | Clear mismatch | Clear rate | Ambiguous |
| --- | ---: | ---: | ---: | ---: |
| basic SQL | 488 | 37 | 7.6% | 69 |
| aggregation | 266 | 36 | 13.5% | 37 |
| single join | 140 | 27 | 19.3% | 24 |
| multiple_joins | 20 | 10 | 50.0% | 4 |
| subqueries | 52 | 13 | 25.0% | 9 |
| set operations | 11 | 4 | 36.4% | 3 |
| window functions | 23 | 9 | 39.1% | 3 |

Training: 120/897 clear (13.4%); validation: 16/103 clear (15.5%). Small complexity strata are descriptive signals, not stable rankings or evidence that every query of that kind is bad. Complexity was inherited from source metadata, not relabeled here.

### Concrete MySQL evidence

IDs below are original source question IDs. “Extended” means a valid small extra fixture exposes a bug hidden by the original sparse data; these extensions are audit-only and never enter training.

| Source ID | Question intent | Target result | Reference result | Fixture |
| --- | --- | --- | --- | --- |
| 2799 | Vegan AND cruelty-free brands | Includes non-vegan Beauty Bliss | Only Green Goddess | Original |
| 7977 | Number of tours in Americas | 1,400 | 2 | Original |
| 74134 | Average sports-car horsepower, 2015–2020 | NULL | 610.3333 | Original |
| 12440 | Rural Africa completion percentage | 100% | 50% | Original |
| 53897 | Oceanic Corp containers, Q1 2020 | NULL | 125 | Original |
| 58364 | Players above their own game average | Jane Doe + Charlie | Jane Doe + Alice | Original |
| 17432 | Count incidents in 2021/2022 | 4,043 | 2 | Original |
| 56196 | Chicago median price | 750,000 | 800,000 | Original |
| 78760 | Above department-average salaries | Finance: 1; IT: 1 | IT: 1 | Original |
| 55283 | Devices and subscribers per region | 6 devices; 6 subscribers | 2 devices; 3 subscribers | Extended |
| 58024 | Night calls spanning midnight | No rows | Urban average: 20 | Extended |
| 30933 | Customers in size M | 1 | 15 | Extended |

See `proof_manifest.json` for the exact reference SQL and any added rows, and `proof_execution.json` for actual server outputs. Two original fixtures mask the particular inspected defect (indices 853 and 947): target and reference both return empty or numerically coincident results. This is precisely why fixture execution cannot establish semantic equivalence.

## Explanation

The existing execution filter did its job for this sample: syntax, names, types, and runtime compatibility are not the main observed problem. Executable SQL can still target the wrong quantity, collapse the requested groups, use an unrelated predicate, or count joined rows multiple times.

Examples of recurring patterns:

- `SUM(year)` or `SUM(cost)` where the question asks for a count.
- A city total where each startup or initiative should have a separate result.
- `MAX(crime_type)` instead of the most frequent crime type.
- A count after joining two independent many-side tables, causing multiplication.
- Inner table names shadowing outer names, so a supposed correlated average becomes a global average.
- Filtering completed courses before calculating the completion-rate denominator, forcing 100%.
- Missing a requested year, adding an unrelated year, or using an impossible overnight `BETWEEN` range.

There is also insufficient-context noise: unspecified “a particular country/year,” missing geographic or completion fields, assumed name-to-gender mappings, and relative dates without an explicit reference date. These deserve clarification; they are not all confirmed wrong targets.

Sparse fixtures mask problems. **161** queries returned no rows and **69** returned nonempty results whose cells were all NULL. Those are observations, not automatic errors: an empty answer can be valid. But they make “query ran successfully” a particularly weak correctness check.

## Limitations

This is one model review of 1,000 questions. It is not an exhaustive audit of all 44,297 IDs and has no independent semantic gold answers. Full supplied contexts were revisited for the 296 candidates, not systematically adjudicated for every initially unflagged pair. There can be missed errors and false positives. Broadly worded, conditional, or underspecified questions were kept separate rather than forced into right/wrong labels.

The 38 comparisons illustrate mechanisms; they are not a second random sample and must not be used to estimate the corpus error rate. Some logic errors appear only on counterexamples; report them as failures of the intended query rule, not as runtime failures on the original data. MySQL 8.4.13 is a fresh engine check, not a recreation of the original 8.4.11 hosted service configuration.

No GPU or paid model-review API was used. The 1,000-query loop took **15.35 seconds** on the ready CPU container; the 76 proof statements took **6.34 seconds**, including their server startup. Image building and in-session semantic review took additional time; these loop timings are not end-to-end turnaround or an exact Modal bill.

## Next experiment / recommendation

1. Review the concrete clear-error examples together and validate the cleaning criteria. Preserve the distinction between definite mismatches and missing context.
2. Audit all retained question IDs for semantic correctness, prioritizing counting, joins, grouping, and subqueries. Repair only when the intended answer is clear and can be checked; quarantine ambiguous cases. Do not drop every aggregation/window/join question based on its category.
3. Recheck corrected targets on the original fixtures plus targeted counterexamples (extra dates, repeated entities, ties, zero matches, multiple children per parent). A parser-only cleanup will miss the observed failures.
4. Apply decisions at question ID level across every response variant and across train/validation. If SQL changes, its explanations/reasoning must be reconciled before reuse. Rebuild tokenized data only after the cleaned source is approved.
5. Validate the cleaned corpus with a new independent random sample, keeping the existing domain split fixed. No dataset changes are authorized or performed by this audit.

Dropping just these 136 sampled IDs would remove known issues but leave the unreviewed majority exposed to the same patterns. The observed 13.6% clear mismatch rate is enough to justify a broader semantic cleanup before treating this dataset as clean SFT supervision.

## Artifacts and run links

The supporting filenames below refer to the audit bundle in local `artifacts/sql_target_audit_1000/` and the Modal Volume directory listed below. This folder publishes the analytical takeaways; the full audit bundle remains in those locations.

- `review.csv`: searchable per-question verdicts, explanations, questions, and SQL for all 1,000.
- `flagged_examples.json`: the 285 clear/ambiguous cases with full schemas and source metadata.
- `semantic_review.json`, `summary.json`, `sample.json`, `sample_manifest.json`: complete audit record.
- `local_mysql.py`: CPU-only isolated MySQL execution runner. `run.py`: original hosted-server attempt; failed at DNS, not a dataset failure.
- [MySQL 1,000-question run](https://modal.com/apps/ansh251/main/ap-UVMjuFCSaaIfxIz9V2wk2S)
- [Target/reference comparison run](https://modal.com/apps/ansh251/main/ap-gLbCFG8ltsnFWAI8mTsaJe)
- Modal Volume: `ansh251/main/sqlgen-sft-data`, directory `/sft/sft-prep-20261206-v1/audits/sql-target-1000/` (mounted as `/vol/sft/...`).
