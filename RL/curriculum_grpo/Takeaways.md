# The curriculum recovered 90 initially unsolved cases. Adaptive sampling recovered 91.

**Keep the adaptive baseline for now.** On the same 471 initially unsolved validation cases, the curriculum recovered one fewer case. Most of its overall sampled accuracy deficit came from questions that SFT-1 could already solve sometimes. Greedy accuracy peaked at update 72. Sampled accuracy barely moved in the last pass.

**Next priority — find out which SQL decisions fail to transfer to Shop SQL.** On the fixed validation panel, the curriculum more than doubled Shop SQL Pass@1, from 5.74% to 12.58%. Yet 222 of 329 Shop SQL cases never produced a correct answer at any of five checkpoints. Start with the [source comparison](#what-did-shop-sql-contribute) and the [teacher diagnostic](#next-experiment) before paying for another curriculum run.

## Question

Would postponing the hardest SQL questions until the model learned easier skills produce more correct answers on questions where SFT-1 went 0/8?

## Prediction

We expected more recoveries than with adaptive sampling. The result did not support that prediction. The earlier observation that top-ups cost 41.8% more generations was a reason to measure efficiency. It could not establish that dropping them preserved accuracy.

## Controlled settings

The [protocol](README.md) used one A10, seed 42, AdamW, a peak rate of 1e-5, KL weight 0.01 and temperature 1. Frozen SFT-1 generated eight Low-budget answers for each of 1,481 training questions. CPU updates revised the rankings using recent training outcomes. We verified all 5,924 distinct question–budget pairs appeared exactly once, with 47,392 training answers and no top-ups. Seven groups had unresolved judgments and were excluded from the gradient. Peak PyTorch memory was 8.37 GiB.

The question rankings changed after each pass, but the proportion assigned to the hardest band was fixed at 0%, 10%, 35% and 55%. A pass could revisit one question with different budgets and skip another entirely. Unvisited questions retained their last score. By update 72 every remaining pair had to go into pass 4, regardless of readiness. We could change **which** questions got early practice, but we never tested whether the model was ready to advance.

The [adaptive baseline](../full_cycle/Takeaways.md) used the same pair inventory but shuffled the questions, sampled 8–16 answers and trained under earlier ordering rules. The [corrected verifier](../verifier/README.md) was used for the curriculum cycle. We rechecked 579 saved sampled answers across three panels, covering all six affected validation questions and unresolved verdicts. This restored 15 correct SFT-1 answers and 26 adaptive answers. It changed no curriculum answers.

## Measured results

### Did accuracy fall on fixed validation questions?

All five checkpoints used the same 250 question IDs in the same four budgets. Greedy uses all 1,000 pairs. For the sampled trajectory we exclude four pairs at every checkpoint because at least one answer lacked a verdict somewhere in the series. Each sampled row below therefore uses the same 996 pairs and 7,968 draws. Pass@1 is the fraction of correct draws. Pass@8 is the fraction of pairs with at least one success.

| Update | Greedy | Pass@1 | Pass@8 | All wrong | Mixed | All correct |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 40.2% | 27.08% | 52.81% | 470 | 475 | 51 |
| 24 | 42.4% | 32.74% | 55.72% | 441 | 456 | 99 |
| 48 | 44.0% | 34.29% | 55.72% | 441 | 438 | 117 |
| 72 | 45.3% | 35.50% | 56.93% | 429 | 446 | 121 |
| 96 | 43.8% | 35.45% | 57.43% | 424 | 457 | 115 |

Between 72 and 96 greedy lost 37 cases and gained 22. Medium budget accounted for 14 of the 15 net losses. The overall change was −1.5 percentage points with a paired 95% interval of −3.3 to +0.3. Pass@1 lost only four correct draws out of 7,968. The model did regress on greedy accuracy on this panel. There is little evidence of a comparable loss in sampled accuracy.

### Did we improve on the previous recipe?

The direct comparison uses 997 cases scored by SFT-1 and both update-96 policies. It needs no intermediate scores. Of the 471 SFT-1 zeros, both policies recovered 63, only the curriculum recovered 27, only adaptive recovered 28 and neither recovered 353. The recovery difference was −0.21 percentage points, with a paired 95% interval from −3.52 to +3.24.

| SFT-1 outcome | Cases | Adaptive correct draws | Curriculum correct draws | Difference |
|---|---:|---:|---:|---:|
| 0/8 | 471 | 179 | 176 | −3 |
| 1–7/8 | 475 | 2,344 | 2,262 | −82 |
| 8/8 | 51 | 392 | 387 | −5 |
| Total | 997 | 2,915 | 2,825 | −90 |

Using all available scores at update 96, adaptive Pass@1 was 36.45% across 1,000 pairs and curriculum Pass@1 was 35.36% across 999. On the 999 shared pairs the difference was −1.13 points (paired 95% interval −2.16 to −0.11). Historical greedy files lack answer tokens. Excluding the six affected questions on both sides leaves 455/976 correct for adaptive and 431/976 for curriculum.

## Explanation

### Why did the training signal shrink?

| Pass | Training visits | All wrong | Mixed | All correct | Unresolved | Visits to initial Low 0/8 | Shop SQL visits |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,481 | 34 | 1,170 | 276 | 1 | 0 | 80 |
| 2 | 1,481 | 336 | 895 | 248 | 2 | 338 | 210 |
| 3 | 1,481 | 663 | 674 | 143 | 1 | 715 | 355 |
| 4 | 1,481 | 879 | 539 | 60 | 3 | 1,007 | 479 |

The curriculum concentrated difficult questions late. Of 879 all-wrong visits in pass 4, 794 came from questions that had already scored zero in profiling. Within this initial-zero group, 263/338, 587/715 and 794/1,007 visits were all wrong in passes 2–4. Membership and budgets still vary within that group. Of 515 initial-zero training questions, 96 were mixed on their first training visit, two were all correct, 416 remained all wrong and one was unresolved.

Mixed groups fell from 79.0% to 36.4% of training visits. A constant group gives no relative correctness signal, although the KL term still applies. The adaptive run's last pass went from 50.2% mixed after eight attempts to 63.1% after top-ups. Curriculum was already below the adaptive run's first eight. The remaining difference cannot be assigned to top-ups alone. Mixed-group counts also do not establish the value of a gradient on unseen questions.

### Did the policy deteriorate as the batches got harder?

We grouped visits by the original Low-budget score from 0 to 8. For each pass we calculated reward and the mixed fraction in each score group. Then we averaged those nine rates using the proportions of those scores in pass 4. This asks what the earlier averages would look like with the same starting difficulty mix. We exclude unresolved profiles and groups. Pass 1 had no examples in the lowest two score groups, so it cannot support this comparison.

| Pass | Usable visits | Observed reward | Reward with pass 4 mix | Observed mixed | Mixed with pass 4 mix |
|---|---:|---:|---:|---:|---:|
| 2 | 1,478 | 51.8% | 19.29% | 60.6% | 38.4% |
| 3 | 1,477 | 32.6% | 19.16% | 45.6% | 35.3% |
| 4 | 1,476 | 19.2% | 19.24% | 36.5% | 36.5% |

The changing question mix accounts for almost all of the drop in average training reward in this comparison. Within the initial 0/8 group, training reward stayed near 5.8%, 4.6% and 5.8% while its share of visits tripled. The schedule allocated more practice to this group without evidence it had become easier. Questions, budgets and policy versions still differ within a score group, so this calculation cannot identify the effect of slowing the schedule.

The fixed validation panel tells a different story. From update 72 to 96, 37 cases moved from zero to at least one correct sample and 32 moved back to zero. Of the 37 **greedy** losses, 31 still produced a correct sample at update 96. These are two different sets of 37 cases. A change in which answer greedy decoding selects is plausible. There is little support for widespread forgetting or a broad loss of exploration. A fall in average token entropy alone cannot tell us which SQL decisions became more confident.

### What did Shop SQL contribute?

| Source | Training questions | Training visits | Mixed visits | Held-out questions | Matched validation pairs |
|---|---:|---:|---:|---:|---:|
| Gretel | 1,200 | 4,800 | 2,924 (60.9%) | 167 | 667 |
| Shop SQL | 281 | 1,124 | 354 (31.5%) | 83 | 329 |

Shop SQL accounted for **19.0% of training visits and 33.2% of validation questions**. Of its 1,124 visits, 736 yielded eight wrong answers, 27 yielded eight correct answers, 354 were mixed and seven were unresolved. Across four visits per question, 118 of 281 Shop SQL questions produced at least one mixed group. Shop SQL contributed 10.8% of all mixed groups and 21.2% of generated training response tokens (948,282 of 4,467,691). Token share is only a proxy for compute. Neither mixed counts nor token counts measure the value of an update.

All sources count in validation. Of 7,968 matched draws at update 96, Gretel contributed 2,494 correct answers and Shop SQL contributed 331. Together they give 2,825/7,968 = 35.45%. Reporting only Gretel gives 2,494/5,336 = 46.74% with **the same weights**. That change in the reported average says nothing about what Gretel accuracy would have been if we had trained only on Gretel. Dropping Shop SQL from validation would hide a real transfer problem.

### Capability ceiling or remaining RL potential?

| Source | Pass@1, start → 96 | Pass@8, start → 96 | Never solved at any of five checkpoints |
|---|---:|---:|---:|
| Gretel | 37.61% → 46.74% | 69.87% → 71.81% | 132/667 (19.8%) |
| Shop SQL | 5.74% → 12.58% | 18.24% → 28.27% | 222/329 (67.5%) |

**Gretel shows a reliability opportunity.** Pass@1 rose 9.13 points while Pass@8 rose 1.94 points. The model increasingly produced answers it could already find. On Shop SQL, 37 previously unsolved cases became solvable and four moved the other way. That is meaningful progress, even though much of the panel remained out of reach.

**The Pass@8 gap is not a forecast of the gain from RL.** With independent samples, even a 10% single-draw success probability gives a 57% chance of success in eight attempts. A verifier can recognize a rare success on a held-out question. Training receives rewards on other questions and must transfer the right decision to this one. The gap is evidence of available correct outputs under sampling. Converting that into reliable single-answer performance requires learning which outputs are correct.

Shop SQL's persistent zeros mean we observed no successes in 40 draws per pair across five changing policies. They do not establish a permanent model ceiling. Repeated failure could reflect weak grounding, missing information, insufficient practice with a composition of skills or correct answers that are simply too rare at temperature 1. Higher sampling temperature alone cannot supply a missing business rule.

### Which parts of Shop SQL differ from Gretel?

We parsed the frozen reference SQL and compared it with the [archived audit of 200 eligible SFT-1 labels](../../SFT/sql_finetuning/qwen_sft/semantic_audit/Takeaways.md). The audit sampled 50 examples per thinking budget. It establishes that patterns existed in the eligible pool. It cannot tell us how often the 8M-token run actually trained on them.

| SQL pattern | Eligible SFT sample | Gretel validation | Shop SQL validation |
|---|---:|---:|---:|
| Contains a join | 31/200 | 0/167 | 32/83 |
| Contains a YYYY-MM-DD date | 9/200 | 12/167 | 45/83 |
| Contains both a date and AND | 5/200 | 8/167 | 42/83 |
| Date and AND among single-table queries | 3/156 | 8/167 | 21/51 |

These skills appear in the SFT sample, but their combinations are much more common in Shop SQL. A date plus AND is a screening flag. AND can occur inside a time range and need not represent an additional business condition.

| Validation slice | Questions | Matched pairs | SFT-1 Pass@1 | Update 96 Pass@1 | Never solved |
|---|---:|---:|---:|---:|---:|
| Gretel, single table | 167 | 667 | 37.6% | 46.7% | 132 |
| Shop SQL, single table | 51 | 204 | 8.2% | 17.3% | 120 |
| Shop SQL, joins | 32 | 125 | 1.7% | 4.9% | 102 |

Single-table Shop SQL remains hard even without date literals. On those 27 questions Pass@1 at update 96 was 19.9%, versus 47.4% on the corresponding Gretel slice. Joins and dates matter, but they cannot explain the entire source gap.

A more specific lead for the teacher is **mapping time expressions to SQL bounds**. Of 24 single-table Shop SQL questions with a reference date, 22 contained none of the exact reference dates in YYYY-MM-DD form. Those 88 pairs reached 13.8% Pass@1 at update 96, and 59 never produced a correct answer across checkpoints. This is a text match only. A date may be written in another format, derivable from an anchor or ambiguous. Inspect examples before deciding which. The historical SFT audit also flagged filter errors, so label quality deserves review alongside frequency.

### Why did the run take 84 minutes?

The earlier 63-minute estimate added 11 minutes of profiling to an assumed 52-minute training block. I omitted the other work from that estimate. The 85-minute estimate used three profiles. This run used one.

| A10 worker activity | Minutes |
|---|---:|
| Training updates including generation | 48.10 |
| One-time profiling | 10.80 |
| Setup and initial validation | 5.24 |
| Four greedy checks | 6.18 |
| Final sampled validation and closing | 8.72 |
| Checkpoint writes, scheduling and other gaps | 5.48 |
| Total | 84.53 |

The worker recorded 5,071.51 seconds. Step timers measure training directly. Other intervals use artifact timestamps and rounded values. CPU verifier preparation took a separate 140 seconds. The later intermediate evaluations were separate jobs.

Modal's hourly resource report showed $2.13 for the completed cycle, $0.60 for the earlier stopped run and about $0.75 for follow-up validation, rechecking and failed startup attempts combined. These are reported usage costs before any credits. The local launcher lost its connection during training. The remote completion receipt, 96 update records, four separate weights files and all five validation panels were verified.

## Limitations

This is one seed. Intervals use 10,000 paired bootstrap draws of whole questions, preserving four correlated budgets. They describe panel uncertainty, not variation across training seeds. Scoring saved answers again cannot undo the older training rewards. The comparison changes ordering, rollout count and training verifier. It identifies where the gap occurred but cannot assign a causal share to any one of those changes.

## Next experiment

**First priority — distinguish missing exposure from failure to apply a familiar skill.** No new training is scheduled. Begin with training-only examples and the saved rollouts. Keep the 250 validation questions out of teacher design and demonstration selection.

1. **Audit exposure.** For each hard Shop SQL training question, find SFT examples with the same operations after masking identifiers and constants. Separate date conversion, categorical values, column selection, join keys and combinations. Check the actual training sample order if available. Report eligible-pool matches separately. Inspect whether the matched labels are correct.
2. **Locate the first wrong decision.** Compare successful and unsuccessful answers within mixed groups. For all-wrong groups, inspect the generated SQL against the reference and fixture. Distinguish wrong schema choices, right column with wrong argument, missing predicate, wrong boundary, wrong join and genuinely underspecified questions. Equivalent SQL should pass by execution. A structure match alone is insufficient.
3. **Give the teacher one missing fact at a time.** On a disjoint diagnostic sample, compare ordinary prompting with only the relevant columns, only normalized filter values or date bounds, only join keys, or a verified plan. Keep model, questions, budgets, seeds and draws fixed. Record Pass@1, transitions out of 0/8 and new failures by error type. An improvement with date bounds suggests testing date grounding. An improvement only with a plan suggests decomposition. If the needed fact is absent from the inference prompt, test how to supply it at inference before expecting distillation to recover it.
4. **Test transfer separately.** A teacher given the answer can make a task easier without teaching the student. Require gains on unseen templates with the privileged information removed, plus Gretel retention. A Gretel-only training comparison answers a different question about specialization and would still need both validation sources.

The [balanced distillation pilot](../balanced_opd/Takeaways.md) offers a reason to try this diagnostic. On 24 failed synthetic development prompts, verified reasoning raised correct teacher continuations from 2/96 to 16/96, or 19/96 with a scoped schema. The distilled student gained 4.25 points of Pass@1 on a separate balanced 100-question sample using one budget per question. On 47 historically hard Shop SQL groups, Pass@8 stayed at 3/47. The overall gain does not establish recovery on the hard cohort. A targeted comparison can tell the team which teacher information merits further work.

**Lower priority.** A slower curriculum could delay the shift until a fixed training probe shows progress. To test it cleanly, keep the verifier and rollout count fixed and compare against shuffled order. The present evidence gives no reason to launch another proportions sweep.

## Evidence

[Completed cycle](https://modal.com/apps/rl-exp/main/ap-EsVL7oy8pNYmdvg25Aiict) · [Intermediate inference](https://modal.com/apps/rl-exp/main/ap-7RuAYmIG1ilnP768AAi4b8) · [CPU recheck](https://modal.com/apps/rl-exp/main/ap-WFjmMmja6p8diLdsxM1GNw) · [Stopped earlier attempt](https://modal.com/apps/rl-exp/main/ap-uowmxTPp9AFHcjz8GG7l3z) · [Rebuild the interactive reports](README.md#rebuild-the-dashboards)

The completed run is `sqlgen-sft-data:/rl_experiments/grpo-curriculum/20261230-215828-curriculum/`, based on `5262d9c`. Keep the earlier interrupted run `20261230-212624-curriculum` separate. It stopped after 11 updates and contains the original restart copies. Do not reuse its old verifier labels.

For the source audit, use the [frozen validation release](../external_source_profile/final_business/Takeaways.md) at `/rl_data/business-60-40-20261229-v1/frozen/validation.jsonl` and `/sft/analysis/qwen-training-label-jev200-20261228-v1/panel.json` on the same volume. Match validation IDs to `cases.csv`. Parse reference SQL with SQLGlot's MySQL dialect, count JOIN and AND nodes by presence, and check for YYYY-MM-DD text. Single-table means one table occurrence and no join. Use `visits.csv` for initial scores and the saved rollout response lengths for token shares. The [interactive dashboard instructions](README.md#rebuild-the-dashboards) describe the five-checkpoint filter.
