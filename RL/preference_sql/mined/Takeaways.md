# Model-mined SQL preference pilot

## Question and prediction

Can preference pairs built from the initializer’s actual SQL errors improve repair performance while retaining already reliable skills? The first synthetic preference pilot improved the training margin but regressed on both frozen validation sources. A directional audit identified extra predicates and longer malformed SQL after that run. We expect a more representative negative side and explicit positive replay to help, with independently sampled development data used to check transfer.

## Controlled settings

- Author new compact business and commerce schemas, and reserve entire synthetic domains for development. Include unfiltered aggregates, simple projections, filters with zero through several predicates, conflicting fields, grouping, join presence and restraint, entity grain, and multiple calendar windows. Generate two populated fixtures and one independent Python result oracle per question.
- Screen the new corpus against all 1,481 frozen RL training questions and all 250 validation questions, previous preference and distillation payloads, staged Shop SQL and official Shop SQL validation and test files. Compare concrete SQL signatures, text and literal-masked variants, all four prompt variants and database/schema identity. Review nearest held-out wording matches.
- Score eight temperature-1 responses from the original 192-prompt OPD checkpoint at update 8. A repair negative must be a complete sampled response whose SQL failed both populated fixtures. Its independently authored correction must pass both oracles. Keep a positive-budget pair only when its naturally generated reasoning passes a conservative compatibility screen. Use newly generated zero-budget examples for other cases. Retain correct natural outputs only when at least six of eight attempts passed both fixtures.
- Select equal unique counts by source and control repeated domains and shapes. Cap filter skew and require at least four authentic add, remove, and replace corrections per source. Require independently reserved development examples for repair and retention. The observed counts determine whether the audited pool qualifies for training.
- Compare RPO-style DPO plus chosen-answer loss with the same chosen-answer loss alone, starting both arms from OPD step 8. Use beta `0.1`, chosen-answer weight `0.5` and learning rate `1e-5`. Positive-only retention samples use the chosen-answer term in both arms. Use the same batches and checkpoint steps in both arms.
- Use independent development rollout seeds. Promote an RPO checkpoint only if overall repair pass@1 improves by at least one percentage point, both source repair slices maintain their baselines, overall retention pass@1 and pass@8 stay within three points, and each source retention slice stays within five points. A promoted RPO candidate can then be compared on the frozen 1,000 prompt variants. The observed development margins guide this pilot decision. They are not a guarantee of preserved ability.

## Artifacts

[Modal candidate audit and sampling](https://modal.com/apps/rl-exp/main/ap-GTbrD6YnVYW2vWzwm0L8gX)

The private run records are under `sqlgen-sft-data:/sft/runs/sft1-step8-mined-preference-v1/`. Locally consumed evidence and the disjointness audit are under `artifacts/rl/sql-mined-preference/`.

## Initial mining and retention expansion

The first 700 questions passed 1,400 native reference checks. The initializer sampled 700 primary groups and 520 zero-budget fallback groups. The selection found 80 balanced repair pairs per source and 13 stable retention examples per source. The independent development domains contained five reliably solved Gretel-style examples and four Shop-style examples. That pool missed the preregistered minimums. No optimizer step ran on it.

The mined repair directions were 10 additions, nine removals and nine replacements in each style. On a rail-survey question, the sampled SQL kept the required grade predicate and missed the site predicate. The independently verified repair adds the site. On an unrestricted mat-dispatch maximum, the sampled SQL added `class_code = 'full'`. The verified repair removes it. On a sawmill lookup, the repair replaces record 1 with the requested record 17. All rejections are actual saved completions.

The retention extension added 416 fresh questions with familiar short identifiers and ordinary single-table skills such as counts, projections, and averages. Their 832 native fixture checks passed. The extension contributes only verified retention examples, using the original six-of-eight threshold. The main pool remains the only source of repair pairs.

[Modal retention audit and sampling](https://modal.com/apps/rl-exp/main/ap-eKV7HWzbUA9gJmUrvy1iYA)

## Final selection and provisional run

The first combined selection hit the size and directional quotas but gave too few places to calendar and relational skills. Both provisional arms completed their updates before the app was stopped. Those checkpoints were set aside before development evaluation. The corrected selector reserves observed failures by intended skill before filling the remaining direction-balanced slots. Both corrected arms start freshly from the original OPD step 8, under a separate `targeted-v2` output namespace.

The final 240 questions contain 80 repairs and 40 stable retention examples per style. All 160 negatives are actual saved step-8 outputs that failed both fixtures. The repair pool includes eight Shop SQL calendar-window tasks, five Shop date-restraint tasks, seven Shop multi-table tasks, five Shop join-restraint tasks, seven Gretel average tasks, and 17 Gretel grouping or HAVING tasks. Gretel filter directions are 12 add, 10 remove and 14 replace. Shop SQL directions are 13 add, 10 remove and 14 replace. A repair can belong to additional structural categories.

All 160 selected repair branches use zero-budget failures. The positive-budget repairs did not meet the conservative shared-reasoning requirements in the final selection. The natural retention completions include 64 zero, 10 low, five medium and one high. This pilot’s direct repair signal is therefore concentrated on SQL generation without a thinking block.

The 59 separate development prompt groups contain 16 repair questions per style, 11 Gretel-style retention questions, and 16 Shop-style retention questions. Checkpoint selection uses this panel independently of the frozen 1,000-prompt holdout.

## Development results

Both corrected arms ran 15 updates from the same original step-8 weights. Steps 4 and 15 were saved. Every row below uses baseline and candidate results from matched development prompt groups. All prompts used eight samples at temperature 1.

| Checkpoint | Repair pass@1 | Retention pass@1 | Retention pass@8 | Preference promotion gate |
| --- | ---: | ---: | ---: | --- |
| preference step-04 | 7.81% → 10.16% | 78.24% → 77.78% | 100.00% → 100.00% | Held |
| preference step-15 | 8.06% → 19.76% | 78.24% → 75.93% | 100.00% → 100.00% | Held |
| chosen_only step-04 | 7.81% → 10.94% | 78.24% → 78.70% | 100.00% → 100.00% | Cleared |
| chosen_only step-15 | 8.06% → 26.61% | 78.24% → 81.48% | 100.00% → 100.00% | Cleared |

### Source detail

| Checkpoint | Gretel repair pass@1 | Shop repair pass@1 | Gretel retention pass@1 | Shop retention pass@1 |
| --- | ---: | ---: | ---: | ---: |
| preference step-04 | 6.25% → 7.81% | 9.38% → 12.50% | 81.82% → 76.14% | 75.78% → 78.91% |
| preference step-15 | 6.25% → 16.41% | 10.00% → 23.33% | 81.82% → 73.86% | 75.78% → 77.34% |
| chosen_only step-04 | 6.25% → 9.38% | 9.38% → 12.50% | 81.82% → 78.41% | 75.78% → 78.91% |
| chosen_only step-15 | 6.25% → 24.22% | 10.00% → 29.17% | 81.82% → 78.41% | 75.78% → 83.59% |

### Common-denominator check

One Shop-style repair group was unavailable on at least one checkpoint. On the same 31 repair groups and 27 retention groups scored across all five checkpoints, repair pass@1 was 8.06% at step 8, 19.76% after preference step 15 and 26.61% after chosen-only step 15. Retention pass@1 was 78.24%, 75.93% and 81.48%, respectively. This common panel confirms the final-step comparison. Gretel retention fell from 81.82% to 73.86% in preference step 15, a 7.95-point decline on the 11 groups. The corresponding chosen-only value was 78.41%, within the five-point source limit.

### Decision

Both preference checkpoints missed the preregistered development gate. Keep the original step-8 checkpoint as the working policy. The frozen holdout was reserved.
- preference step-04 missed the following thresholds. retention/gretel_style beyond the retention margin.
- preference step-15 missed the following thresholds. retention/gretel_style beyond the retention margin.

The development questions are synthetic and share broad skills with the training pool. The sample is small, and most groups use the zero budget. These limits matter when interpreting an isolated per-source change. The matched controls used the same prompts and sampling settings. Five focused loss, selection and gate tests passed. The local full suite had the same 16 failures and errors recorded on clean main, including unavailable plotting dependencies and sandboxed networking tests.

[Targeted training and development evaluation](https://modal.com/apps/rl-exp/main/ap-wkzcjDFbfw0T9yApMgsSZ0)

## Balanced GRPO validation follow-up

The follow-up used all 83 frozen Shop SQL questions and a seeded sample of 83 frozen Gretel questions, each under all four budgets. Mined preference step 15 scored 28.77% greedy and 18.21% sampled pass@1. On the same graded prompt groups, the OPD initializer scored 21.29% sampled pass@1. The archived GRPO step-120 checkpoint scored 38.10% greedy and 30.30% paired sampled pass@1. [Full balanced validation results](Balanced-Validation.md)
