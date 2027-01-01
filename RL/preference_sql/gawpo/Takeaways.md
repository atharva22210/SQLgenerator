# Semi-online GAW-PO for Text-to-SQL

## Question and prediction

Test whether gradient-aligned preference updates and more diverse unrestricted errors improve real SQL execution from distillation step 8. A useful checkpoint should preserve parseability and accuracy on mastered questions while improving held-out decisions in identifiers, expressions, and values.

## Initial audit of the 1,000-pair run

The frozen pool contained 1,000 questions on 701 distinct printed schemas, two rename-invariant schema layouts, and 34 chosen query structures. Median SQL-side model-token edit distance was seven, mean 6.63, 90th percentile ten, and maximum 30. The prior objective scored 4,979 chosen and 3,476 rejected tokens in the hard-masked preference windows. The archive contains 72 free responses and 928 responses sampled after a supplied shared SQL stem.

| Exclusive primary change | Pairs | Distinct schemas | Chosen query structures | Rejected preference-window tokens |
| --- | ---: | ---: | ---: | ---: |
| Clause keyword | 495 | 410 | 22 | 1,846 |
| Logical operator | 243 | 215 | 17 | 716 |
| Comparison operator | 23 | 23 | 3 | 274 |
| Identifier | 31 | 30 | 7 | 55 |
| Expression, aggregation, or join-specific edit | 63 | 59 | 7 | 87 |
| Predicate value | 99 | 96 | 12 | 201 |
| Multiple families in one pair | 46 | 45 | 14 | 297 |

WHERE was the edited top-level component in **545 pairs** spanning 403 distinct schemas and supplied **2,650 of 3,476 rejected preference-window tokens**, about 76%. There were 106 WHERE additions and 157 removals. Across pairs with multiple changes, 50 pairs explicitly changed a comparison operator, 43 changed an ordinary column, 24 changed a grouping column, two changed a join key, seven changed an aggregate function, and zero changed the selected table. Predicate-value edits include 39 dates, 17 numeric values, and 83 strings, with overlaps across multi-edit pairs. The taxonomy counts entire clause inclusion or omission once, so introducing WHERE does not also inflate column, value, and operator coverage.

The 30-prompt real prefix diagnostic was itself heavily concentrated on filters. All observed next-decision gains occurred on WHERE problems, from 31 to 67 correct choices across 208 attempts. Hard identifier, expression, and value decisions were 0/80 in both checkpoints. This is consistent with a coverage imbalance. The comparison-operator gain also occurred despite only 50 explicit operator changes in the pool, so the audit alone cannot explain the difference in learnability. New coverage measurements must distinguish a question's family from what its negative actually gets wrong.

## Previous-run behavior and learning rate

The 1,000-pair localized run used AdamW with constant learning rate 1e-5 and clipping at 1.0. In those logs the mean unclipped gradient norm was 2.71 over the first 13 updates and 0.73 over the last 13. Mean chosen NLL fell from 0.749 to 0.148, the average preference margin rose from 3.52 to 28.84, and mean replay KL rose from 0.0053 to 0.0071. Those training batches differed in content.

On 24 fixed archived rows, chosen SQL mean log probability rose from −0.726 nats/token at step 8 to −0.536 at update 13 and −0.091 at update 164. Rejected SQL moved from −0.510 to −0.475 to −0.898. Full parameter displacement from the initializer measured 0.410 and 2.995 at the two updates. Real validation pass@1 went from 21.54% to 20.02% to 17.27%, while SQL parseability went from 85.28% to 78.73% to 62.39%. The starts and endpoints support a conservative schedule and direct generation checks.

## GAW-PO and computational profile

Implement the paper's detached inverse logit-gradient scaling on full chosen responses. For each rejected token, a forward-mode JVP computes its gradient projection onto the paired chosen direction and the active dataset mean chosen direction. The larger dot product is divided by the maximum absolute value for the response, and its negation enters a sigmoid. The same detached weights multiply the policy and fixed-reference negative log probabilities. The fixed DPO reference remains distillation step 8. The snapshot producing a block supplies its weights. [GAW-PO paper and projection derivation](https://arxiv.org/html/2610.01511v1#A4)

The verified full-parameter smoke measured 48,564,432 parameters, 7.70 seconds for 24 pairs and peak PyTorch memory of 1.15 GiB on an A10. Two positions agreed with explicit reverse-mode gradient dots within 4.2e-7 of the response-scale normalization denominator. Mean weight was 0.498 in the old rejected edit windows and 0.482 elsewhere in the SQL. These archived rows show modest reweighting and do not establish its impact on real answers. The one-update optimizer smoke fit in 2.46 GiB. Its weighted preference and NLL gradient norms were 2.96 and 1.55, with cosine +0.74. Replay/shared KL began at the fixed reference and its gradient was close to numerical zero.

Initial configuration uses beta 0.1, NLL 1.0, KL 0.6, peak LR 5e-6 and floor 5e-7. It plans 80 global updates with four warmup updates and cosine decay, with up to 20 updates per snapshot. The optimizer state and schedule persist across refreshes. Evaluation snapshots are saved every 10 updates. The preservation terms use complete verified chosen and replay trajectories and apply forward KL to replay and identical SQL generation contexts.

## Expanded data and refresh controls

The screened candidate release covers the previous skills and adds explicit table and column choice, join keys, aggregation, arithmetic, subqueries, predicate values, and comparison/connective contrasts with independent fixture answers. Strict validation separation uses the existing frozen RL, official Shop SQL and prior synthetic development manifests. Native verification uses two fixture populations. Scoped read-only MySQL sees the complete response from the original prompt. The unrestricted miner prioritizes valid near-misses and quarantines unverified, equivalent and unavailable outcomes. Existing verified WHERE pairs are kept. The final release must report realized edit families, subcategories, and mining history rather than claim coverage from candidate counts.

A refresh uses a frozen current policy, fixed verified chosen responses, and four unrestricted samples per queried training prompt. When a prompt yields no verified new negative it is skipped. A block combines new negatives with a smaller preserved share of older ones. Unchanged optimizer state, a fixed DPO reference, prompt identities, exact negative tokens and block-local weight identities are checked at the boundaries.

### Frozen initial preference release

The first expansion screened 8,832 unrestricted questions with four Step-8 attempts per question. The frozen release has 6,000 unique questions across 2,967 schema families. It retained all 1,000 existing pairs and added 5,000 free-response pairs. Overall, 5,072 negatives are free responses and 928 are inherited conditioned responses. Mining on the high-budget prompt capped the initial free response at 160 tokens; longer failures did not enter the preference pool. Native acceptance required executable mismatches or explicit model failures on both fixtures, with a controlled malformed-SQL subset.

| Assigned decision family | Pairs |
| --- | ---: |
| Table and column identifiers | 1,674 |
| Expressions, aggregation and joins | 1,421 |
| Predicate values | 1,421 |
| Clause keywords | 609 |
| Comparison operators | 479 |
| Logical operators | 243 |
| SQL syntax | 153 |

The assigned subcategories include 632 table, 633 ordinary column, 209 grouping-column, 78 ordering-column, and 122 join-key repairs. The pool includes 204 aggregation function, 205 arithmetic, 144 subquery, and 44 join-type repairs. There are 302 date and 301 numeric predicate-value repairs. The older WHERE supervision was preserved. The pool still has thinner direct coverage of some isolated logical and join-type decisions, as shown in the per-subcategory receipt.

The style split is 2,987 synthetic Gretel-style and 3,013 synthetic Shop-style records. The budget split is 1,679 zero, 1,460 low, 1,405 medium and 1,456 high. The candidate audit found zero flagged overlaps across 2,033 protected records under exact and normalized similarity checks. Several structural signatures still recur across distinct question families. This check is a guard against leakage and does not prove that arbitrary paraphrases have been ruled out.

The frozen replay pool has 161 unique correct trajectories, including the 120 previously verified and 41 additional native-verified free responses whose questions were outside the preference pool. The first 160 active preference pairs were all sampled freely. Of their positives, 95 were natural, 14 minimally repaired, 43 reference demonstrations, and eight archived verified answers.

## Evaluation and decision

The frozen early sentinel uses 16 Shop SQL and 16 Gretel questions, each across all four original budgets, with eight temperature-1 attempts and greedy decoding. It is compared to a fresh step-8 baseline; the fixed 166-question real panel is reserved for the selected checkpoint comparison. Prefix results are reported by local correction family and by the all-wrong versus mixed cohort. Those saved 30 real probes are a small diagnostic. No checkpoint is selected from margin gains alone.

### First-block measurements

The early panel has 128 question-budget prompts. One prompt group had an unavailable sampled verdict, leaving 127 common groups. Greedy uses all 128.

| Checkpoint | Greedy | Pass@1 | Pass@4 | Pass@8 | SQL parseability |
| --- | ---: | ---: | ---: | ---: | ---: |
| Distillation step 8 | 29.69% | 20.87% | 44.33% | 54.33% | 86.42% |
| Update 10 | 30.47% | 20.96% | 43.78% | 54.33% | 86.71% |
| Update 20 | 29.69% | 21.56% | 42.37% | 51.18% | 84.45% |
| Update 30 | 32.03% | 20.47% | 43.71% | 53.54% | 85.33% |
| Update 40 | 30.47% | 21.56% | 44.97% | 55.91% | 85.93% |
| Update 50 | 32.03% | 21.95% | 44.56% | 54.33% | 85.33% |
| Update 60 | 32.03% | 20.37% | 43.80% | 55.12% | 85.04% |
| Update 70 | 32.81% | 20.28% | 43.06% | 53.54% | 84.06% |
| Update 80 | 30.47% | 20.96% | 44.23% | 54.33% | 85.24% |

The first 160-pair weight computation took 45.22 GPU seconds, and peak PyTorch allocation for the block was 2.88 GiB. At updates 10 and 20 the weighted preference gradients had L2 norms 3.61 and 4.36, the NLL norms were 1.38 and 1.44, and the KL norms were 0.56 and 0.29. Preference-versus-KL cosine was −0.152 and −0.096. The larger NLL coefficient did not dominate the preference term in these measured batches. Mean rejected weight on aligned tokens after divergence was 0.485 and on edited tokens was 0.493. The average difference is small in this block.

The first 20 updates passed the configured early gate. A platform limit on parameter metadata interrupted the first refresh launch. The refresh deck was moved to the volume. The original active selection, checkpoint and optimizer are immutable across retry.

### First refreshed block

The update-20 policy generated four unrestricted samples for each of 480 training questions. The next optimization block selected 120 newly verified negatives and 40 older negatives, paired with the same frozen positives. Each active pair was free-running. The schedule continued from the saved optimizer state. The full-parameter weight computation took 43.78 GPU seconds for 160 pairs and the block peaked at 2.79 GiB of PyTorch allocation.

Update 40 beat the starting model by 0.69 points in sampled pass@1 and 1.57 points in pass@8 on the sentinel. Parseability was 0.49 points lower. Sampled pass@1 was 13.49% on Shop SQL and 29.49% on Gretel. Across the sentinel, update 40 produced about four fewer response tokens per sample and met the thinking-budget rule in 93.01% of samples versus 90.35% at step 8. These measurements use a small panel also used for checkpoint selection.

At updates 30 and 40 the preference/NLL/KL gradient norms were 3.35/1.39/0.49 and 2.88/1.55/0.39. The preference/KL cosine remained slightly negative at −0.057 and −0.060. Update 40 had a substantially larger margin than update 30 on its own training batch, while the change in unrestricted pass@1 was modest. Batch composition and sequence lengths vary, so the fixed-token panel gives a cleaner view of changed token likelihood.

The second refresh generated 1,172 eligible negative proposals over 480 questions and produced 46 verified correct replay candidates. The next block again used 120 refreshed and 40 earlier negatives. At update 50 the weighted preference/NLL/KL norms were 2.74/1.80/0.36. At update 60 they were 4.15/1.65/0.86. Update 50 led the sentinel in sampled pass@1 through the first 60 updates. Parseability through update 60 remained within 1.97 points of the initializer, although sampled accuracy varied by checkpoint.

The third refresh generated 1,157 eligible negative proposals across 480 questions and 50 correct replay candidates. Each of the three refreshes used four unrestricted rollouts per queried question. Across all four optimization blocks, 640 preference slots covered 498 unique questions and included 360 newly refreshed slots. The 640 replay slots covered 258 unique questions. The preference exposures included 176 identifier, 148 predicate-value, 148 expression/aggregation/join, 64 clause, 63 comparison, 25 logical and 16 syntax corrections. The 6,000 released pairs supplied the active subsets. This pilot did not measure a full pass through the expanded pool.

Training reached the planned limit of 80 updates with all eight intermediate checkpoints saved. The decline thresholds did not trigger. Update 50 qualified for the full comparison because it had the highest sentinel sampled pass@1 among checkpoints within 2.5 points of baseline parseability. Update 80 returned to approximately baseline pass@1 despite higher likelihood of training positives.

### Fixed-token preservation diagnostic

Score all policies on the first block's exact 160 training pairs. The log probabilities are in natural-log units per token. Larger values mean the policy assigned higher probability to those tokens in the recorded context.

| Checkpoint | Full chosen responses | Full rejected responses | Rejected edited SQL tokens | Shared SQL before divergence | Shared SQL after divergence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Distillation step 8 | −0.854 | −0.829 | −1.734 | −0.099 | −0.104 |
| Update 20 | −0.724 | −0.846 | −1.799 | −0.078 | −0.092 |
| Update 40 | −0.674 | −0.855 | −1.843 | −0.077 | −0.089 |
| Update 60 | −0.654 | −0.858 | −1.854 | −0.075 | −0.087 |
| Update 80 | −0.648 | −0.858 | −1.855 | −0.074 | −0.087 |

There are 1,903 rejected edit positions, 644 shared SQL positions before divergence and 2,842 text-aligned positions after divergence. After-divergence positions are the same text under different histories. Their likelihood increased under the rejected trajectory despite the lower likelihood of the full rejected completion. Mean EOS log probabilities remained within 0.0001 nats of zero on both branches. This is direct evidence for selective suppression on observed training contexts. It cannot by itself establish semantic generalization or isolate GAW-PO from the stronger anchors and smaller learning rate.

Across blocks the central 90% of edited SQL token weights was approximately 0.40–0.58. The 95th percentile for shared SQL tokens after divergence was approximately 0.50. Average weights differed by less than 0.01, so the selectivity was concentrated in a tail rather than a uniform increase in weight on every edit. Full-parameter weights for each 160-pair block took 43–45 GPU seconds, and the largest observed training-block allocation was 2.89 GiB on an A10.

### Training exposure by decision

The 640 optimizer slots contained **549 distinct chosen/rejected token pairs** on **498 unique questions**. Counts below come from consumed batches. The primary target is the tag used to sample an example. The broader count includes secondary changes recorded by the SQL tree diff, so a question can count in several rows.

| Decision | Primary targets in the release | Unique questions as primary target | Training slots as primary target | Unique questions with any such edit |
| --- | ---: | ---: | ---: | ---: |
| Table selection | 632 | 37 | 42 | 144 |
| Ordinary column selection | 633 | 44 | 46 | 222 |
| Aggregation function | 204 | 15 | 16 | 80 |
| Predicate value | 1,421 | 122 | 148 | 144 |

Grouping, ordering and join-key corrections bring primary column-related coverage to 111 unique questions. The 15 aggregation-function questions cover the zero, low, medium and high thinking budgets in counts of 1, 9, 3 and 2. The 122 predicate-value questions include 43 string, 33 date, 32 numeric and 14 null or Boolean corrections. The short run left most of the new coverage in the pool unused.

### Full real holdout

The balanced panel contains 83 Shop SQL and 83 Gretel questions. Each has four original system prompts and budgets. Greedy has 664 question-budget groups. The sampled comparison uses 661 groups with eight usable native outcomes from both checkpoints. Three Shop SQL groups had at least one unavailable judgment and were excluded from both sampled columns. Temperature is 1 for sampled decoding. Pass@1 is the mean fraction of correct samples within a group. Pass@4 is the fraction expected to have a correct result when four of the eight attempts are drawn without replacement.

| Source | Checkpoint | Greedy | Pass@1 | Pass@4 | Pass@8 | SQL parseability |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All | Distillation step 8 | 30.57% | 21.18% | 37.65% | 44.02% | 85.14% |
| All | GAW-PO update 50 | 31.48% | 21.52% | 37.33% | 44.02% | 84.32% |
| Shop SQL | Distillation step 8 | 11.14% | 7.64% | 16.73% | 21.58% | 79.98% |
| Shop SQL | GAW-PO update 50 | 12.35% | 8.05% | 17.48% | 22.80% | 77.62% |
| Gretel | Distillation step 8 | 50.00% | 34.60% | 58.37% | 66.27% | 90.25% |
| Gretel | GAW-PO update 50 | 50.60% | 34.86% | 56.99% | 65.06% | 90.96% |

Overall native executability increased from 53.67% to 54.46% and thinking-budget adherence increased from 89.26% to 92.80%. Mean response length fell from 99.57 to 95.37 tokens, with truncation at 0.057% versus 0.038%. Shop SQL gained 1.22 points of pass@8 while Gretel lost 1.21 points. The aggregate probability of finding a solution in eight attempts was unchanged. Shop SQL parseability declined by 2.35 points.

On the common groups, 370 had all eight attempts wrong at each checkpoint. Of those groups, 347 stayed unsolved, 23 gained a correct attempt and another 23 lost their last correct attempt. The count of groups with all eight correct rose from 18 to 32, and mixed groups fell from 273 to 259. There were 22 correct-from-incorrect and 16 incorrect-from-correct greedy groups. A paired bootstrap resampling whole questions with all their budgets gave approximate 95% intervals of −0.60 to +1.25 percentage points for the +0.34-point pass@1 change, −1.97 to +1.96 for pass@8 and −1.95 to +0.25 for parseability. The Shop SQL parseability interval was −4.29 to −0.38 points. These intervals describe the held-out question sample in this run. They do not capture variation across training runs.

| Reasoning budget | Common groups | Change in pass@1 (points) | Change in pass@8 (points) |
| --- | ---: | ---: | ---: |
| Zero | 166 | +0.98 | +2.41 |
| Low | 164 | −0.08 | +3.66 |
| Medium | 166 | +0.08 | −1.81 |
| High | 165 | +0.38 | −4.24 |

### Held-out results by SQL decision

The categories overlap and use the requirements of the reference queries. Scores measure complete native execution at temperature 1. Arrows compare distillation step 8 with update 50.

| Reference requirement | Questions | Pass@1 | Pass@8 |
| --- | ---: | ---: | ---: |
| Multiple physical tables | 32 | 2.28% → 2.68% | 12.70% → 12.70% |
| Named output column | 121 | 21.33% → 21.48% | 44.72% → 44.31% |
| Named column in a filter or join condition | 151 | 18.22% → 18.37% | 39.77% → 39.77% |
| Any aggregation | 149 | 21.06% → 21.02% | 43.84% → 43.34% |
| `COUNT` | 66 | 18.89% → 19.56% | 42.37% → 43.13% |
| Aggregates other than `COUNT` | 87 | 22.41% → 21.54% | 45.24% → 42.94% |
| Literal in a predicate | 150 | 18.34% → 18.49% | 40.03% → 40.03% |

Every multi-table validation prompt required all the tables it showed, leaving table subset selection untested. These 32 questions were all from Shop SQL. Their parseability fell from 76.69% to 71.53%, and all-wrong groups remained at 110 of 126.

On Shop SQL, parseable rollouts with reference-matching output expressions and physical tables increased from 788 to 848. Unknown-column and unknown-table errors fell from 771 to 712 and from 87 to 56. SQL parser rejections rose from 480 to 551, concentrated around SELECT and FROM. This pattern suggests improved grounding in some outputs alongside more malformed queries. The AST match is a rough check on the opening of the query because alternative SQL forms can return the same result.

### Verified-prefix decisions

The same 30 real Shop SQL probes supplied identical correct SQL prefixes to both models. Eighteen questions had never solved in the earlier free-running cohort and 12 had mixed outcomes. Each question was sampled eight times. A correct next decision measures the first relevant SQL atom under the supplied prefix. Native correctness requires the model to complete the rest of the query successfully.

| Next-decision family | Questions | Step 8 | Update 50 |
| --- | ---: | ---: | ---: |
| Clause keyword | 6 | 6/48 | 6/48 |
| Comparison operator | 6 | 15/48 | 16/48 |
| Table or column identifier | 13 | 9/104 | 9/104 |
| Expression or aggregation | 2 | 8/16 | 8/16 |
| Predicate value | 2 | 1/16 | 2/16 |
| Stop or continue | 1 | 0/8 | 0/8 |
| Total | 30 | 39/240 | 41/240 |

The previously unsolved subset improved from 11 to 12 correct decisions in 144 attempts and stayed at 2/144 complete correct queries. All 72 next-decision attempts on the nine previously unsolved identifier questions missed the intended identifier at each checkpoint. The mixed cohort went from 28 to 29 correct next decisions and from 26/96 to 24/96 native successes. The additional comparison and predicate-value successes came from one attempt apiece. Larger, balanced evaluation is needed to make separate claims for values and expressions.

## Explanation and limitations

The experiment improved how the policy treats edited and shared SQL fragments in known contexts. The larger held-out panel and the fixed-prefix diagnostic show little transfer. Fixing the old data imbalance at the release level was insufficient at this training exposure. Stronger likelihoods on the answer trajectories coincided with more all-correct groups but no net reduction in all-wrong groups. This explains why the experiment offers little evidence for a broader reward pool for a later GRPO run.

The trial used one seed and jointly changed data coverage, negative refreshes, token weighting, preservation and learning rate. It cannot identify a single cause. Active training touched 498 unique preference questions. Some isolated corrections were still thin, successful replay was much smaller than the preference pool, and the held-out prefix panel was dominated by WHERE questions. The reported results do not establish what a full pass through the pool would do.

## Decision and next experiment

Keep distillation step 8 as the starting checkpoint. Keep update 50 as a diagnostic checkpoint. For a follow-up, use the same verified preference and replay batches, the same optimizer schedule, and multiple seeds. Compare NLL plus KL with and without GAW-PO while holding the refresh plan fixed. Add a balanced held-out decision deck for identifiers, expressions, values, and clause or operator choices. Use unrestricted execution and all-wrong group frequency to decide whether any checkpoint is worth promoting.

## Run artifacts

| File or directory under `artifacts/rl/semi-online-gawpo/` | Contents |
| --- | --- |
| `coverage.json` | Previous pool's per-pair changes, schemas, mining modes, operators, edit distances and gradient-window counts |
| `initial-selection.json` | The frozen 6,000 preference pairs and 161 replay trajectories |
| `initial-fixtures.json` | Populated MySQL fixtures and alternate populations for the verified examples |
| `candidate-audit.json`, `coverage-receipt.json` | Held-out overlap audit, family and subcategory counts, and native verification receipts |
| `projection-profile.json`, `blocks/`, `weight-distributions.json` | Full-parameter smoke, per-block pair and weight identities, weight quantiles and distributions, schedule and training diagnostics |
| `metrics/`, `fixed-token-likelihoods.json` | Unrestricted and conditioned evaluation and fixed training-token diagnostics |
| `metrics/training-exposure-by-decision.json`, `metrics/validation-by-decision.json`, `metrics/posthoc-error-audit.json` | Actual optimizer exposure by decision, held-out metrics by category and source, and the SQL failure audit |

Modal stores checkpoints and raw decoding results under `sqlgen-sft-data:/sft/runs/sft1-step8-semi-online-gawpo-v1/`. The frozen release SHA-256 is `770b568aa33bbaaef0ec436ab7b591e6afe6e0454a810c1408636d8e1c7342c4`. The full test suite completed successfully with 584 tests run and one skipped. [Mining and native receipts](https://modal.com/apps/rl-exp/main/ap-wY6dH2DZr2UWgsqgN0Ll5r) · [First training block](https://modal.com/apps/rl-exp/main/ap-a0KWXGLaZD2KXIhiby54vs) · [Resumed semi-online run](https://modal.com/apps/rl-exp/main/ap-8ESYqlq2aFtM5jbsKqhi7W)
