# Localized DPO with minimally edited SQL

## Question and prediction

Does restricting the preference term to the edited decision reduce suppression of already-correct SQL and improve transfer to held-out Gretel and Shop SQL? The predicted effect is smaller loss of probability on unchanged clauses than with full-sequence DPO. Better decoded accuracy on real questions is a separate, unmeasured prediction until both checkpoint evaluations finish.

## Controlled settings

- Initialize all arms from the original 192-prompt distillation step-8 checkpoint. Use the same 194 training prompts, ordering, seed 715123, and one pass of 13 updates. Save optimizer and model state at updates 4 and 13.
- A uses chosen-answer NLL and replay KL. B adds full-sequence DPO. C adds DPO only on the edited decision. Use AdamW, learning rate 1e-5, batch 16, microbatch 4, gradient clipping at 1, beta 0.1, chosen NLL weight 0.5, and forward replay KL weight 0.5. The preference term, when enabled, has weight 1.
- Keep the full verified correct SQL under chosen NLL in all arms. Replay uses the same 120 verified step-8 trajectories and frozen distributions across all arms. Thinking is context in the preference pairs. The original budgets are 0, 55, 79 and 512 reasoning tokens.
- Use the original fixed 166-question validation set, split evenly between Gretel and Shop SQL, with all four budget prompts, eight matched draws at temperature 1 and separate greedy decoding. The recorded step-8 samples provide the baseline. The original 116 disjoint counterfactual development questions use their frozen budget prompts and both native fixtures.

## Data and native audit

Build each chosen query from an archived incorrect step-8 SQL query. Retain changes limited to one top-level decision, preserve unreferenced output aliases and unchanged SQL tokens, and require the resulting syntax tree to match the intended correction. SQL text and thinking in every rejected completion are the actual archived model tokens. Archived preference provenance and frozen evaluation membership were rechecked. The small supplement came from previously mined failures in the original disjoint contrast training release.

The native verifier accepted all 74 edited pairs on both fixtures and reproduced the rejected verdicts. The pool has 50 WHERE repairs, 23 projection or aggregate-expression repairs, and one HAVING repair. It includes between three and 19 pairs in every source-style and budget cell. The final matched training set combines these 74 pairs with 120 verified replay trajectories.

For replacements, compare the token spans from their first differing token up to the common suffix. For insertions or deletions, score the actual next token of the shorter branch when its edit span would otherwise be empty. This token can be an existing clause or the real SQL closing delimiter. The scored ranges contain no added stop token. Shared suffixes contribute to full-sequence DPO and fall outside the localized preference spans. Chosen NLL still scores the entire correct SQL response.

## Measured results

All arms completed 13 updates and saved both requested checkpoints. Peak PyTorch allocated memory was 1.47 GiB for A and 1.68 GiB for both preference arms on A10 GPUs. The gradient norm exceeded the common clipping threshold on five of 13 updates for A and all 13 for B and C.

### Fragment suppression

Each value below is the change in mean log probability per token relative to the initializer, under the original rejected prefix. Positive values mean the measured continuation became more likely.

| Probe | Milestone | A | B | C |
| --- | ---: | ---: | ---: | ---: |
| 74 edited decisions | 4 | −0.1025 | −0.1776 | −0.1859 |
| 74 edited decisions | 13 | −0.2777 | −0.6009 | −0.6221 |
| 28 unchanged whole clauses after the decision | 4 | +0.0203 | +0.0078 | +0.0090 |
| 28 unchanged whole clauses after the decision | 13 | +0.0392 | +0.0218 | +0.0203 |
| 30 shared lexical suffixes after the decision | 13 | +0.0424 | +0.0066 | +0.0162 |
| 54 whole clauses from the original audit | 13 | +0.0270 | +0.0097 | +0.0092 |

The localized loss increased its focus on the edited decision. It scored 434 of 1,679 chosen SQL-side tokens and 256 of 1,497 rejected SQL-side tokens, including a real competing boundary token when a branch was empty. At update 13 the rejected decision lost approximately 0.62 nats per token under C, compared with 0.60 under B. Whole clauses after the repair gained approximately 0.020 nats per token under C and 0.022 under B. Across example-resampled draws, the approximate 95% interval for C minus B on unchanged whole clauses was −0.010 to +0.008 nats per token.

The broader lexical suffix check favored localization slightly at the final milestone. Its corresponding interval of approximately −0.004 to +0.024 spans zero. The original 54-clause check also had nearly identical rejected-context means under B and C. Under the chosen prefixes of the newly edited pairs, whole-clause gains were +0.103 for A, +0.095 for B and +0.056 for C.

### Decoded validation

Greedy accuracy covers all 664 question-budget prompts. Pass@k and rollout quality use the 657 prompt groups that completed all eight native verdicts for all seven evaluated models. The seven excluded groups were all Shop SQL. This denominator is fixed across the entire table.

| Checkpoint | Greedy | Pass@1 | Pass@4 | Pass@8 | SQL parseability | Mixed groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initializer, distillation step 8 | 30.72% | 21.42% | 37.78% | 43.68% | 85.22% | 267 |
| A, update 4 | 31.33% | 21.42% | 37.37% | 44.14% | 85.14% | 258 |
| B, update 4 | 31.02% | 21.37% | 37.68% | 44.14% | 84.65% | 263 |
| C, update 4 | 31.17% | 21.40% | 38.11% | 45.21% | 84.67% | 270 |
| A, update 13 | 30.12% | 21.21% | 36.84% | 42.77% | 86.00% | 252 |
| B, update 13 | 30.57% | 20.62% | 36.30% | 43.68% | 84.00% | 262 |
| C, update 13 | 31.48% | 21.29% | 37.69% | 43.99% | 84.36% | 262 |

Each held-out question contributes one prompt per original reasoning budget. The sampled source breakdown has 325 Shop SQL and 332 Gretel prompt groups.

| Checkpoint | Shop SQL pass@1 | Shop SQL pass@8 | Gretel pass@1 | Gretel pass@8 |
| --- | ---: | ---: | ---: | ---: |
| Initializer, distillation step 8 | 8.04% | 22.15% | 34.53% | 64.76% |
| A, update 4 | 8.42% | 22.15% | 34.15% | 65.66% |
| B, update 4 | 8.08% | 23.69% | 34.38% | 64.16% |
| C, update 4 | 8.31% | 24.31% | 34.22% | 65.66% |
| A, update 13 | 8.38% | 22.15% | 33.77% | 62.95% |
| B, update 13 | 7.46% | 22.15% | 33.51% | 64.76% |
| C, update 13 | 7.77% | 22.15% | 34.53% | 65.36% |

On the 116 disjoint synthetic development questions, final pass@1/pass@8 were 7.97%/21.55% for A, 6.03%/20.69% for B, and 5.93%/19.83% for C, versus 5.28%/15.52% at initialization. These development scores use both fixtures.

At update 4, C added 30 held-out groups with at least one correct rollout and lost 20 previously solvable groups. Two of the 30 newly solvable groups produced two or more correct rollouts. Shop SQL accounted for 13 newly solvable groups and six losses, with one newly solvable group producing two correct samples. At update 13, Shop SQL had 12 gains and 12 losses. These are native execution outcomes under the existing verifier.

At update 13, C changed pass@1 by −0.13 percentage points versus the initializer, +0.67 points versus B and +0.08 points versus A. Approximate 95% paired intervals, resampling whole questions within each source and retaining their budget groups, were [−1.14, +0.86] points versus the initializer, [+0.08, +1.29] versus B, and [−0.74, +0.89] versus A.

## Explanation

Localization preserved more overall pass@1 than full-sequence DPO and produced the highest early pass@8. Most of the early pass@8 gain faded by the final checkpoint. On Shop SQL, final pass@8 returned to its baseline and pass@1 fell by 0.27 points. The highest final greedy score was C at 31.48%, five additional prompt groups correct out of 664 versus initialization. The sampled pass@1 and synthetic development results give little evidence that C is a stronger starting policy than step 8.

The mask removed direct preference gradients on the suffix, as the focused gradient test verifies. The model still changed the probability of useful clauses after the edited decision. After the same training pass, B and C were close on complete unchanged clauses, and both gained less in rejected contexts than the chosen-only arm. Masking one part of the objective does not freeze shared weights or the distribution in later contexts.

## Decision and next experiment

Keep the original distillation step-8 checkpoint for the next comparison. Preserve C at update 4 as a checkpoint with a measured early exploration gain. If it is reconsidered for GRPO, first reproduce the Shop SQL reward coverage advantage across fresh rollout seeds on the same held-out questions. The one-run result establishes a hypothesis about early coverage and does not justify another preference cycle on this pool.

## Limitations

- This is one training seed and one small pass. The intervals resample questions and describe paired uncertainty on these panels. Variation across training seeds remains unmeasured.
- The preference set is dominated by filters. Results for joins, ordering and many grouping decisions remain unmeasured. The fragment audit's 28 new whole clauses cover 23 pairs.
- For two insertion cases, the shorter branch's first real token is a newline. The preference objective scores that actual continuation, so the local comparison also has a formatting signal. Mid-query stop tokens were never added.
- The whole-clause comparison measures the same fixed suffixes under saved token histories. It does not measure how often a decoded model picks those clauses or establish that fragment changes caused the accuracy changes.
- Both preference arms used minimally edited pairs. The older non-minimal experiment used different rows and a different update count, so any difference versus that old run does not isolate minimal editing.

## Run artifacts

Training and evaluation artifacts are written under `sqlgen-sft-data:/sft/runs/sft1-step8-localized-dpo-v1/`.

[Native audit](https://modal.com/apps/rl-exp/main/ap-6H5KQ153O7wVU03oZKaF7r) · [Matched training and evaluation](https://modal.com/apps/rl-exp/main/ap-EaCciFWmi9NknQjKSUUsQR) · [Fragment probe](https://modal.com/apps/rl-exp/main/ap-2pPN5aSLNPQqczegeJGMpZ)

The complete metric artifact includes mixed and constant reward groups, truncation, reasoning length and pass@k by source and budget. Raw rollout records and the selection are stored alongside it under `artifacts/rl/localized-dpo/`. The full local suite completed successfully with 576 tests run and one skipped.
