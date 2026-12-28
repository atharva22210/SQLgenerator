# FINCH extension for the business RL dataset

## Question

Can a verified, compact FINCH accounting and business cohort produce mixed SFT-1 rewards often enough to justify a 60:20:20 Gretel, Shop SQL, and FINCH schedule?

## Prediction

Unmeasured before the run. Meaningful accounting identifiers and short schemas may help SFT-1. The accounting ledger also introduces transaction deduplication and finance terminology, which can be harder than the earlier Gretel prompts.

## Controlled settings

- Freeze the FINCH publisher revision `bb92e53ba0fdd0c5a2804667bad47f9d0c1b65ad`. Use its row-level original partition metadata. Use a separate upstream question index for Spider and BIRD and corroborate BookSQL using the FINCH paper and an independently released labeled BookSQL sample. Preserve upstream attribution and license terms. [FINCH release](https://huggingface.co/datasets/domyn/FINCH/tree/bb92e53ba0fdd0c5a2804667bad47f9d0c1b65ad) · [FINCH paper](https://openreview.net/pdf?id=UPqaV3iqdX)
- Give BookSQL-derived rows priority. Select up to 200 candidate training rows plus an independently reserved validation cohort, with database ownership set before JEV. Cap repeats of each normalized SQL template. Require compact one- or two-table schemas, populated original data, typed SQLite-to-MySQL result equivalence, JEV semantic acceptance, and native fixture-strength checks.
- Run the original SFT-1 checkpoint at 8,000,025 tokens. Encode the exact original SFT prompt formats and zero, low, medium and high thresholds of 0, 55, 79 and 512 reasoning tokens. Generate eight independent samples at temperature 1 and a separate greedy decode per prompt and budget.
- Evaluate the mixed-reward gate only on prompts with eight available execution rewards. Report parseability and reasoning lengths on generated samples. Positive-budget adherence requires a closed, nonempty thinking block within its prompt ceiling. Zero-budget adherence requires no thinking block.
- Expand toward 400–500 verified training rows if at least 30% of fully scored groups are mixed overall and each budget has observed mixed groups. Preserve independent validation and all official held-out data. No policy training.

## Measured results

### Gretel and Shop SQL scoring recovery

The original 1,512 prompt–budget groups were recovered from saved responses. This includes all 124 groups in the missing shard. No inference was rerun. The verifier found three unavailable sampled responses in three groups after isolating known SQLGlot parser failures. It classified 58 recorded MySQL `ER_WRONG_VALUE` responses as invalid generated queries using the original execution evidence. The first-pass reports are archived separately. The revised source breakdowns and token statistics are in the business release's `goldilocks-metrics.json` and `baseline-metrics.json`. [Scoring recovery](https://modal.com/apps/rl-exp/main/ap-idl14Xg2tPldnAnKs9JB9t) · [MySQL error reference](https://dev.mysql.com/doc/mysql-errors/8.0/en/server-error-reference.html)

### FINCH provenance

The pinned index contains 75,725 rows. Its BookSQL component labels 61,753 rows as training and 7,154 as validation. All 99 rows in the separately released Ragas sample matched the upstream training label in FINCH. The official BookSQL train file still returned HTTP 403, so this corroboration covers the publisher's partition lineage and the independently cross-checked sample. The upstream BookSQL card lists CC BY-NC-SA 4.0. FINCH lists CC BY-NC 4.0, and the Spider and BIRD publishers list CC BY-SA 4.0. [BookSQL license](https://huggingface.co/datasets/Exploration-Lab/BookSQL) · [Ragas split sample](https://docs.ragas.io/en/v0.4.1/howtos/applications/text2sql/) · [Spider license](https://yale-lily.github.io/spider) · [BIRD license](https://bird-bench.github.io/)

The initial screening attempt hit two setup issues. Archive sidecars were mistaken for CSV fixtures, and the JEV request builder refused the shared fixture directory. The retry excludes sidecars, supplies bounded source previews to JEV, and retains the same audited candidate IDs, SQLite answers, and native fixture-strength gates.

### FINCH pilot

The source pass staged 444 potential candidates, including 415 upstream training records across the selected training database groups and 29 candidates in separately reserved validation groups. The 415 were 210 BookSQL, 170 Spider, and 35 BIRD. All staged prompts used one table. In the pinned release, every query using an explicit join was labeled hard. The pilot prioritized the publisher’s easy and medium labels. BULL was excluded because the original split and license were not independently verified.

The audit checked 2,588 files, including 195 existing RL artifacts, and 1,477,633 distinct historical texts. It blocked 104 historical, RL, or official held-out overlaps. It recorded 0 unresolved audit paths. The cleared pool had 320 training and 20 validation candidates.

Pilot screening finished 220/220 assigned cases. JEV, native SQLite–MySQL parity, and fixture-strength checks accepted 44.

The lossless ledger projection finished 111/111 assigned BookSQL rechecks and accepted 26 additional training rows. The fixture includes every original ledger row. The two omitted columns contained mixed integer or float and text values, and no retried query read them.

Verified pilot rows included 66 training candidates and 4 independent validation candidates. SFT-1 was assigned 64 distinct training prompts. The profile-source counts were 10 bird, 24 book_sql, 30 spider.

Native scoring processed 40/256 prompt–budget groups. All eight rewards were available for 40 groups. Mixed rewards occurred in 1 groups (2.5%).

| Budget | Complete / generated | Greedy | Pass@1 | Pass@4 | Pass@8 | Parseability | Mixed | All correct | All incorrect |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | 10/10 | 0.0% | 1.2% | 5.0% | 10.0% | 41.2% | 1 (10.0%) | 0 | 9 |
| low | 10/10 | 0.0% | 0.0% | 0.0% | 0.0% | 56.2% | 0 (0.0%) | 0 | 10 |
| medium | 10/10 | 20.0% | 0.0% | 0.0% | 0.0% | 56.2% | 0 (0.0%) | 0 | 10 |
| high | 10/10 | 10.0% | 0.0% | 0.0% | 0.0% | 58.8% | 0 (0.0%) | 0 | 10 |

| Budget | Sample reasoning median / p90 | Sample adherence | Sample truncation | Greedy reasoning median / p90 | Greedy adherence | Greedy truncation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| zero | 0 / 0.0 | 97.5% | 0.0% | 0 / 0.0 | 100.0% | 0.0% |
| low | 47.5 / 65.1 | 78.8% | 0.0% | 45 / 55.7 | 90.0% | 10.0% |
| medium | 69 / 91.4 | 71.2% | 0.0% | 75 / 100.5 | 70.0% | 10.0% |
| high | 90.5 / 152.3 | 98.8% | 0.0% | 79 / 101.4 | 100.0% | 0.0% |

The expansion gate did not pass. The active dataset is the existing 60:40 Gretel and Shop SQL release.

## Explanation

The BookSQL component originates from one SQLite database. The validation reservation therefore uses other source database groups. It does not use the publisher's official BookSQL validation examples.

## Limitations

Historical near-duplicate screening applies the lexical and literal-template rules to the mounted corpus. That evidence cannot rule out every semantic paraphrase. Native SQLite and MySQL parity is checked for the candidate's reference result.

## Next experiment

Use the measured reward distribution and validation results to decide whether FINCH merits expansion. No GRPO run is part of this task.
