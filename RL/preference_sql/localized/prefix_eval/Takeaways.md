# Shop SQL with a previously generated prefix

## Question and prediction

Did the scaled localized-DPO checkpoint learn individual SQL decisions that its unassisted decoding obscured? If so, it should make more correct decisions than distillation step 8 when both models receive the same valid beginning of an answer. The full query may still fail if later SQL breaks.

## Controlled settings

- Compare original distillation step 8 with update 164 from the 1,000-pair localized-DPO run. This is an inference-only comparison.
- Use the original Shop SQL questions and budget prompts from the frozen GRPO validation set. The unsolved cohort had zero correct step-8 samples out of eight under the selected budget. The mixed cohort had both verified correct and wrong samples under the selected budget.
- Take the conditioning history from an actual step-8 failure. It includes the model-written thinking if present and the exact SQL tokens up to the first changing decision. Stop before the complete changed SQL atom so part of the answer is not supplied. Use one selected prefix per question per cohort. Select prefixes without looking at the final checkpoint.
- Verify the original wrong continuation and the corrected completion on the same native MySQL fixture. The correction must pass and the original must have an execution-result mismatch. Both evaluated checkpoints get the identical saved history, eight temperature-1 draws with matched seeds, and one greedy draw.
- Score the first expected lexical SQL decision separately from full SQL parseability and native execution. Harmless identifier quoting and query-ending style are treated as equivalent in the decision check. Other equivalent SQL can receive full-query execution credit even when it uses a different local formulation. Also score both fixed decision strings directly under the supplied prefix, without sampling.

## Selection

The frozen source contains 258 previously all-wrong and 72 mixed-reward Shop SQL prompt groups with complete verdicts. We retained 18 and 12 questions, respectively, where a meaningful previously generated prefix could be verified. The replayed examples mainly concern WHERE predicates. Three questions appear in both cohorts under different thinking budgets. Paired observations within a cohort use one observation per question.

## Measured results

All 30 prefixes completed eight scored rollouts per checkpoint. The next-decision numbers measure the first expected SQL atom under the supplied history. Full-query pass@1 is native successes divided by draws. The pass@8 column counts questions with at least one native success.

| Cohort | Checkpoint | Correct next decision | Full-query pass@1 | Full-query pass@8 | Parseability |
| --- | --- | ---: | ---: | ---: | ---: |
| Previously unsolved, 18 questions | Step 8 | 11/144 (7.64%) | 2/144 (1.39%) | 1/18 (5.56%) | 92.36% |
| Previously unsolved, 18 questions | Localized DPO final | 30/144 (20.83%) | 1/144 (0.69%) | 1/18 (5.56%) | 63.89% |
| Previously mixed, 12 questions | Step 8 | 28/96 (29.17%) | 26/96 (27.08%) | 9/12 (75.00%) | 91.67% |
| Previously mixed, 12 questions | Localized DPO final | 45/96 (46.88%) | 18/96 (18.75%) | 4/12 (33.33%) | 75.00% |

The paired next-decision improvement was approximately 13.2 points on the unsolved cohort and 17.7 points on the mixed cohort. Approximate 95% intervals from resampling questions were [−0.7, +29.2] and [+4.2, +34.4] points, respectively. The fixed correct-vs-wrong decision log-probability margin also improved, by 1.05 nats and 2.21 nats, respectively. The checkpoint that learned the local choice still produced less parseable SQL under the supplied history.

The hard-case gains were concentrated on clause keywords and comparison operators. On 10 unsolved prompts targeting an identifier, expression, or literal, both checkpoints scored zero out of 80 next decisions. For the mixed cohort, that category improved from 18 to 26 correct local choices across 56 draws.

On the cached unassisted draws for these exact prompts, the final checkpoint's parseability was 50.00% for the unsolved cohort and 64.58% for the mixed cohort. With the supplied prefix it was 63.89% and 75.00%. Its pass@8 was 2/18 and 4/12 without conditioning, compared with 1/18 and 4/12 with conditioning. The prefix changes what the model sees at the pivot and is not an accuracy rescue on these cases.

## Explanation

One unsolved question asks for the average refund amount for damaged returns. We supplied the model's own saved `SELECT AVG(refund_amount) AS average_refund_amount FROM returns` prefix. Step 8 continued with the expected `WHERE` keyword zero times in eight attempts. The final checkpoint supplied it eight times. It still failed all eight full queries. One continuation wrote `WHERE condition = 'appropriatility_date'` where the reference requires `WHERE reason = 'damaged'`.

The training improved the sampled next decision in both cohorts under a fixed, valid beginning. The regression persisted after that beginning was supplied, including on questions step 8 could sometimes solve. This shows that prefix generation alone cannot account for the observed failures. Some following tokens and multi-token decisions also went wrong.

## Limitations and next experiment

The sample is small and restricted to executable step-8 errors with a verifiable correct prefix. It is dominated by filters. A matching SQL atom is a narrower criterion than a fully correct semantic decision. For example, a reference comparison and an equivalent BETWEEN expression can start differently. Full-query native results are reported independently, using the existing frozen Shop SQL fixtures. The prefix also contains the original model-written thought for thinking budgets, so the intervention does not separate reasoning-prefix errors from SQL-prefix errors in unassisted generation.

A follow-up that holds the first edited atom fixed as well could locate where the remaining invalid suffix begins. This run took no optimizer steps.

## Run artifacts

The local `artifacts/rl/localized-dpo-1000/prefix-diagnostic/` directory contains the deck, raw rollouts, metric summaries, and per-decision evidence. Raw Modal outputs are stored under `sqlgen-sft-data:/sft/runs/sft1-step8-localized-dpo-1000-v1/prefix-diagnostic-v1/`. [Modal inference](https://modal.com/apps/rl-exp/main/ap-Y6q1wD6Ru3zOxkj1oO60dG)
