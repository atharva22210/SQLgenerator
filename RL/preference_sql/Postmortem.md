# Why the synthetic SQL preference pilot regressed

## Question and scope

Did the pilot teach the wrong SQL, fail to optimize the preference pairs, or learn a preference that did not transfer to generation? The comparison uses the same 996 fully scored prompt–budget groups for OPD step 8 and preference step 12, eight temperature-1 samples per group. The 996 groups contain 668 Gretel groups and 328 Shop SQL groups. I audited saved responses, both components of the preference loss, and the exact prompt and answer distribution used for training. An inference-only probability probe read the initializer and four saved preference checkpoints. No optimizer updates ran during this audit.

**The pairs were execution-verified. Their direction and coverage were the stronger problems.** The dataset taught the model to restore missing predicates and distinguish two controlled SQL continuations. The same training pressure favored extra predicates on real prompts, while weakening previously successful SQL completions. The experiment shows a transfer failure for this dataset and combined objective. Separating the contributions of the curriculum, rejected-answer construction, supervised anchor, learning rate and update count would require controlled runs.

## What changed in actual generation

| First native outcome | Gretel, step 8 → preference | Shop SQL, step 8 → preference |
| --- | ---: | ---: |
| Correct | 1,976 → 1,678 | 209 → 140 |
| Executed with incorrect result | 2,036 → 2,154 | 667 → 450 |
| Unknown column or qualifier | 569 → 720 | 762 → 768 |
| SQL syntax or parse failure | 399 → 470 | 520 → 750 |
| Session-dependent SQL | 25 → 37 | 208 → 271 |

These are the first verdicts over 5,344 Gretel and 2,624 Shop answers. A rise in early failures changes which answers can enter later categories. Shop produced fewer executable wrong answers alongside 230 additional syntax failures and 69 fewer correct answers. The smaller wrong-result bucket therefore does not show improved semantics.

Gretel parseability dropped from 91.7% to 90.8%, while Shop SQL fell from 79.9% to 72.0%. Gretel's largest added error modes were unknown identifiers and wrong results that still executed. The unknown-column failures with a name outside the shown schema and the query's own output aliases rose from 514 to 672. The matching Shop comparison was 590 to 651. Names unique to the synthetic schema inventory accounted for only a few of these outputs. The evidence supports weaker schema grounding. Direct copying of synthetic-only names accounted for very few failures.

### Missing filters fell, extra filters grew

These are clause comparisons among locally parsed SELECTs with a parseable reference. They are structural signals. Equivalent rewrites, especially range representations and joins, can change predicate counts without changing semantics. The checked examples below illustrate actual errors.

| Parsed-query behavior | Gretel, step 8 → preference | Shop SQL, step 8 → preference |
| --- | ---: | ---: |
| No non-date filter when the reference has one | 362/3,881 (9.3%) → 113/3,846 (2.9%) | 427/1,822 (23.4%) → 224/1,629 (13.8%) |
| More non-date predicates than the reference | 268/4,897 (5.5%) → 1,193/4,834 (24.7%) | 412/2,089 (19.7%) → 846/1,874 (45.1%) |
| Date predicate when the reference has none | 47/4,533 (1.0%) → 113/4,478 (2.5%) | 48/975 (4.9%) → 167/893 (18.7%) |

Median SQL length grew from 23 to 26 tokens on Gretel and 30.5 to 42 on Shop SQL. Median Shop SQL syntax-error outputs grew from 43.5 to 57.5 tokens. On Shop SQL, parser reports of multiple `WHERE` clauses rose from 4 to 26, and unexpected-token reports from 180 to 270. Overall truncation was below 0.1% at both checkpoints. These changes point to longer and more complicated SQL. Generation limits account for very few failures.

### Source-specific failures

- **Gretel metrics, grouping and projection.** Among executable wrong results with comparable SQL, grouping or HAVING differences rose from 352/2,033 to 427/2,145. Projection differences rose from 551 to 625. Aggregate or DISTINCT differences rose in absolute count from 714 to 734, with a slightly lower share of the larger mismatch bucket. Reference `AVG` pass@1 fell from 44.24% to 35.49% over 180 prompt groups. `SUM` fell from 34.96% to 30.09% over 172. The preference dataset covered sums, so lack of a particular aggregate in the data cannot explain the whole Gretel regression.
- **Shop SQL joins.** The 125 groups whose reference required a join produced 28 → 8 correct answers over 1,000 rollouts. SQLGlot parser failures on this slice rose from 227 to 322. Candidate SELECTs mentioning every gold table fell from 485 to 466 out of 1,000, while parsed candidate SELECTs fell from 745 to 657. Table mention among the remaining parsed responses did not fall. The main observed deterioration was completing valid executable SQL on relational prompts, alongside individual extra join predicates and invented qualifiers.
- **Shop SQL anchored dates.** The 96 explicit-anchor groups had 15 correct rollouts at each checkpoint. Session-dependent functions on this slice rose from 198 to 237 out of 768 responses. More model outputs attempted date constraints, while correct anchored-date execution stayed flat. For a last order date question, the trained model added `YEAR(order_date) = 2023`, a bound the user had never requested.

### Concrete paired examples

| Held-out question | Step 8 → preference | What changed in a saved answer |
| --- | ---: | --- |
| Total quantity of ingredients used in lunch dishes | 0/8 → 2/8 | `WHERE name = 'lunch'` became `WHERE Meal = 'lunch'`, matching the verified filter. |
| Food safety violations in each restaurant in 2021 | 0/8 → 3/8 | `COUNT(*)` became `SUM(violation_count)` at the same restaurant grain. |
| List California construction permits issued in 2021 | 7/8 → 0/8 | A previously correct `SELECT permit_number` became `SELECT *`, changing the requested output columns. |
| Count orders placed by customers in London | 2/8 → 0/8 | A valid orders–customers join and `c.city = 'London'` gained `AND o.port = 'London'`. The shown `orders` schema has no `port` column. |
| Last order date for customer 2 | 1/8 → 0/8 | The model kept `MAX(order_date)` and the customer predicate and added an invented 2023 restriction. |

Across the holdout, 35 groups gained an executable success and 89 lost their last one. Eight of the lost groups had previously produced at least four correct rollouts. All four thinking budgets lost pass@1, including zero. Fixed-fixture execution can sometimes credit unintended SQL when a reference returns zero or no records. As a sensitivity check, I removed empty, scalar zero and scalar null references from both sides. Gretel pass@1 still fell from 37.05% to 31.49% across 664 groups, and Shop SQL from 6.73% to 4.15% across 301 groups. The regression persists independently of those easy result collisions.

## Where the dataset was weak

1. **The filter contrasts were one-sided.** Every chosen query had a `WHERE` clause. Across all 192 pairs, 30 chosen answers had more non-date predicates than their rejected answer, and 12 had more date predicates. None of the pairs rewarded reducing either predicate count. This direction matches the observed decrease in omissions and increase in extra conditions. A dataset can have correct labels and still teach an imbalanced rule.
2. **Names and domains were diverse relative to the SQL programs.** The 96 Gretel-style pairs used 14 abstract SQL shapes and one schema layout of seven columns. The real Gretel holdout had 106 abstract shapes and a median of four columns. The 96 Shop-style pairs used 10 shapes and no three-table examples. The real holdout had 59 shapes, including six three-table questions. The synthetic Gretel set had zero `AVG` or `MIN` chosen examples, versus 45 and nine real reference questions respectively. Twelve Shop date-anchor pairs all used the previous completed quarter from July 17, with dates shifted across three years. Real prompts included month, quarter and year windows. Matching broad error labels did not ensure coverage of the decisions encountered in generation.
3. **The wrong answers were controlled local edits.** The median pair changed one token block. Chosen and rejected SQL averaged 92% token similarity, and every rejected query was executable on both fixtures. These are good pairs for isolating a specific distinction, with limited coverage of real failure chains that combine invented identifiers, misread intent, malformed SQL and incorrect aggregation. The chosen query was longer than the rejected query in 88 pairs and shorter in 29. That asymmetry is a possible source of length pressure. The first-divergent-token probe below shows that learning was more specific than a length shortcut alone.
4. **Training conditioned SQL on short canned reasoning.** The 144 positive-budget pairs reused 16 reasoning phrases, typically about 11–12 tokens. Natural held-out reasoning medians ranged from 44 to 91 tokens across the original positive budgets. The loss only covered the SQL suffix and used the same reasoning for chosen and rejected. This creates a context mismatch when the model must generate its own reasoning, while the regression under the zero budget shows that the mismatch is only one part of the story.

## What the objective learned

I teacher-forced exact SQL suffixes at preference updates 0, 1, 4, 8 and 12 using identical contexts across checkpoints. The training probe used all 192 pairs. The held-out pair probe used 154 baseline-generated correct and executable-incorrect SQL pairs, selected using the saved step-8 outputs alone. Both answers in each real pair were placed after the same saved step-8 prefix. A separate stratified probe scored 256 verified canonical reference continuations with fixed step-8 prefixes. These are conditional probability diagnostics. Execution pass rates come from the actual regenerated holdout.

| Fixed-context probe | Gretel | Shop SQL |
| --- | ---: | ---: |
| Synthetic chosen mean log probability per token | −1.32 → −0.94 | −1.54 → −1.07 |
| Synthetic mean probability on the first chosen token that differs from rejection | 49.8% → 63.3% | 35.2% → 53.0% |
| Synthetic mean probability on the competing rejected token at that position | 7.4% → 4.7% | 12.7% → 4.6% |
| Real previously successful SQL mean log probability per token | −0.091 → −0.141 | −0.231 → −0.320 |
| Real executable wrong SQL mean log probability per token | −0.397 → −0.463 | −0.626 → −0.751 |
| Real conditional chosen-minus-rejected mean sequence margin | +7.55 → +7.72 nats | +9.16 → +9.78 nats |
| Canonical held-out SQL mean log probability per token under fixed prefixes | −0.433 → −0.428 | −1.004 → −0.910 |

The first differing token was already ranked above its rejected counterpart on 155 of the 192 synthetic pairs before training. That rose to 171. Summed chosen likelihood increased on all 192 training pairs, and summed rejected likelihood increased on 183. Most tokens in a pair were shared, so the model can lower the exact wrong decision token while raising the whole rejected sequence. The local decision probe provides direct evidence that the intended contrast was learned on the synthetic inputs.

On real held-out pairs, the preference margin also rose slightly because wrong continuations lost more probability. Previously working answers nevertheless lost absolute probability. That decline is visible by update four and continues toward update twelve on these fixed candidate continuations. Canonical SQL confidence on fixed contexts was flat to better, especially for Shop SQL. Those results can coexist because the model spreads probability among multiple answers and generates without a correct SQL prefix at evaluation time. Better compatibility with a canonical answer when teacher-forced does not establish that the model will generate it. This result is consistent with a shift in the distribution of free-running SQL, including more unnecessary conditions and more malformed queries, even while the chosen-versus-rejected score improves.

The held-out pair selection starts from the initializer's successful samples. This selection traces what happened to known working completions. The full sampled run measures accuracy. The 256 canonical cases also condition on a fixed earlier prefix. Intermediate snapshots were not freely sampled in this audit, so the generation accuracy of steps 1, 4 and 8 remains unmeasured. The full paired generation comparison shows the end-to-end regression at step 12.

## What I would change before training again

First balance predicate contrasts in both directions. Include clean unfiltered queries as positive examples, pairs where removing an invented qualifier is the correction, and contrasts that replace a wrong value or join key without adding clauses. Pair generated failures from the starting model with independently verified repairs on new, disjoint development schemas. Include valid but semantically wrong answers and a measured share of actual identifier and syntax failures. Broaden Gretel AVG, MIN, projections and simple requests. Broaden Shop date windows, multi-hop links and entity counts. Keep plain Gretel retention cases so preserving existing performance is an explicit target.

Then isolate the objective with a short matched comparison of chosen-only versus preference-plus-chosen on exactly the same pairs, starting from the same step-8 checkpoint. Use a separate development panel to stop at the first sign of broad regression and reserve the frozen validation for the final comparison. Monitor both chosen and rejected absolute log probabilities and execute the sampled outputs. This pilot gives evidence for changing the data coverage and monitoring absolute likelihood. A separate controlled comparison could evaluate beta, anchor weight or learning rate.

## Evidence

The `postmortem` artifact folder contains matched count and operation summaries, predicate and syntax diagnostics, fixed-context probability trajectories, reference sensitivity flags, and sampled examples. The examples include some execution-equivalent outputs that are helpful for identifying fixture ambiguities. The table above uses manually checked cases. The two focused loss tests continue to pass.

[Five-checkpoint probability probe](https://modal.com/apps/rl-exp/main/ap-G95fyezG4qoJZu8PubYysu) · [Typed reference sensitivity audit](https://modal.com/apps/rl-exp/main/ap-TRRRtnOiRz8x0Wqq3kxj61)
