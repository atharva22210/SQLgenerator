# Checking the saved high-thinking SQL training targets

Only 7,454 of 13,110 Qwen high-thinking SQL targets matched their references on
the saved MySQL fixtures. This audit motivated a filtering experiment; it did
not itself change data or train a model.

## Question

How often do Qwen's saved high-thinking training queries agree with the original
Gretel reference queries? Could target quality be part of the high-budget problem?

## Prediction

Some disagreement was expected: the original training export required parsing
but did not require reference execution agreement. No numerical rate was predicted.
Disagreement alone cannot tell us which of the two queries is correct.

## Controlled settings

| Setting | Value |
| --- | --- |
| Audited pool | Exactly 13,110 IDs from the finalized `sql/train/high` manifest |
| Teacher targets | Existing Qwen outputs; no regeneration or retokenization |
| Membership / integrity | Final exported bin, one-to-one source-ID joins, verified manifest and shard hashes |
| Reasoning label | High means 80–512 student reasoning tokens; low/medium cuts are 55/79 |
| Execution | Reference and Qwen SQL on the same isolated literal CREATE/INSERT fixture |
| Comparator | MySQL 8.4.13; compare columns, duplicate-aware rows, NULL/numeric values; respect reference outer ORDER BY |
| Startup check / full audit | First 20 source-ID-sorted pairs / all 13,110 |
| Resources | Two CPU cores, 4 GiB RAM, two-hour timeout, no GPU |

The original source group and finalized length bin are not interchangeable.
The student sees the schema, question and budget; it never sees the Qwen system
instructions or fixture INSERT values.

## Measured results

The full audit completed on December 15, 2026. The 20-pair startup check produced
13 matches and seven disagreements, without execution errors. Two smoke matches
were empty and four all-NULL. The smoke was not a random estimate of the whole pool.

| Full-audit outcome | Examples | Share of all 13,110 |
| --- | ---: | ---: |
| Matching results | 7,454 | 56.86% |
| Different results; both queries executed | 4,588 | 35.00% |
| Qwen SQL execution error | 1,068 | 8.15% |
| Reference / fixture / infrastructure errors | 0 | 0% |

Both queries ran for 12,042 pairs; 38.10% of those disagreed. Keeping only matches
would remove 5,656 high traces (43.14%). Among matches, 1,404 were both empty and
868 all-NULL: 2,272/7,454 (30.48%) give particularly weak correctness evidence.

| Common Qwen execution error | Count |
| --- | ---: |
| Unknown column | 380 |
| ONLY_FULL_GROUP_BY violation | 302 |
| Nonexistent table | 154 |
| SQL syntax error | 102 |

These categories are not the complete error list; see [diagnostics](diagnostics.json).
Of the 4,588 disagreements, 2,121 changed column count; 472 had both results empty
but different numbers of columns. All 132 downloaded journals passed checksum
and unique-ID checks, and independent recomputation reproduced every summary count.

| Saved student reasoning length | All high targets | Matching targets only |
| --- | ---: | ---: |
| Examples | 13,110 | 7,454 |
| Total reasoning tokens | 1,361,847 | 753,333 |
| Mean | 103.88 | 101.06 |
| Median | 94.0 | 93.0 |
| 90th percentile | 132.0 | 125.0 |
| 95th percentile | 156.0 | 145.0 |
| 99th percentile | 257.0 | 238.47000000000025 |
| Range | 80–465 | 80–454 |

## Explanation

SQL parsing did not guarantee executability or agreement. The high bin contains
substantial target disagreements and execution failures, so inspecting data before
more training was justified. That does not prove data quality caused the model's
high-versus-low accuracy gap. Some Qwen queries may be better than their references.

Filtering changes saved reasoning lengths only modestly: mean length falls 2.71%,
and every retained target still fits the 512-token high ceiling. There is no
measured reason here to change the cap or rewrite token IDs. The later
[filtering comparison](../../../SFT/sql_finetuning/filtered_original/takeaways.md)
measures the model effect; this audit measures target agreement.

## Limitations

One sparse fixture can hide wrong SQL, particularly with empty or NULL results.
Mismatches can reflect a wrong teacher, wrong reference, ordering ties or
nondeterminism. CURRENT_DATE-like expressions use the audit date. The selected
illustrative examples are not a representative sample. This audit does not
verify the reasoning text or establish the benefit of filtering.

## Next experiment

Compare filtered and unfiltered training with explicit control of the sampler
and actual token exposure. Inspect changes in operation mix before claiming a
cleaner pool caused an accuracy change. The original sources stay unchanged.

## Sources and reproduction


Source volume: `ansh251/main`, `sqlgen-sft-data`, directory
`/sft/sft-prep-20261206-v1/qwen_teacher/qwen-coder7b-full-c200/`.
Audit output is written below its separate `audits/` directory; each summary
records source and execution-code hashes. Per-row journals retain source IDs,
queries, saved trace lengths, and comparison outcomes.

```sh
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m pretraining_experiments.qwen_sql_teacher.high_budget_audit.run --limit 20
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m pretraining_experiments.qwen_sql_teacher.high_budget_audit.run
.venv/bin/python -m unittest discover -s tests -p test_high_budget_audit.py
```
