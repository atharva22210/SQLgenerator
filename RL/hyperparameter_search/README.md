# Choosing a learning rate and KL penalty for SQL GRPO

**Selected layout.** We used one A10 per trial with the sampler and learner colocated. See the [decision and results](Takeaways.md) for the selected settings.

Which settings help our 50M model answer more SQL questions correctly on the first try while still following the requested thinking budget?

The [single-GPU profile](../infrastructure_selection/part_b_rl_profiling/exp_1f_colocated_rl/Takeaways.md) showed that the training loop works. It used different questions at every update, so its training rewards cannot tell us which settings generalize best. We compared settings on the same validation questions. The [experiment summary](Takeaways.md) explains the ranges and compares all seven runs.

## Stage 1 · How large should each optimizer step be?

A higher learning rate lets the optimizer change the model faster. With only 24 updates, a small rate may leave accuracy unchanged. A large rate could improve SQL accuracy early but also make the model less reliable at following a thinking budget. Keep the KL penalty fixed while comparing three peak rates.

| Run | Peak learning rate | KL coefficient β | What we want to learn |
|---|---:|---:|---|
| LR1 | 1e-6 | 0.01 | How much does the 1F setting improve over SFT-1 in one pass? |
| LR2 | 3e-6 | 0.01 | Does a threefold increase improve accuracy without hurting adherence? |
| LR3 | 1e-5 | 0.01 | Does a tenfold increase help further or destabilize training? |

### Follow-up at higher rates

The highest initial rate led at update 24. We tested two more rates under the same controls to see whether that trend continued.

| Run | Peak learning rate | KL coefficient β |
|---|---:|---:|
| LR4 | 3e-5 | 0.01 |
| LR5 | 1e-4 | 0.01 |

## Stage 2 · How close should the model stay to SFT-1?

The KL penalty discourages the learned policy from moving away from the frozen supervised model, SFT-1. The coefficient β controls the strength of that penalty. The measured KL tells us how far the policy actually moved. Keep the selected learning rate fixed.

| Run | Peak learning rate | KL coefficient β | What we want to learn |
|---|---|---:|---|
| KL1 | Stage 1 choice | 0 | Does removing the penalty improve SQL accuracy or hurt adherence? |
| KL2 | Stage 1 choice | 0.01 | Reuse the selected stage 1 run as the comparison point. |
| KL3 | Stage 1 choice | 0.05 | Does a stronger penalty preserve behavior at an acceptable accuracy cost? |

This requires **seven training runs including the follow-up**. Every new run starts from SFT-1 with a fresh optimizer. Stage 2 reuses the selected rate and the existing comparison measurements. It never continues training from a stage 1 checkpoint.

## What stays fixed

- **Training data.** One pass through [1,481 training questions](../external_source_profile/business_pool/takeaways.md). Freeze the question order, one balanced budget assignment per question and sampling seeds across runs. Generate eight fresh answers per question, or 11,848 planned answers per run.
- **Update size.** Use 23 updates of 64 questions and a final update of nine questions. Average that final loss over the actual eligible answers. The 1F profiler only ran full batches, so verify the partial batch before launching a sweep.
- **Learning rule.** Use [standard GRPO](../infrastructure_selection/part_b_rl_profiling/exp_1e2_grpo_correctness/README.md) with within-question standard deviation normalization and equal weighting of answers after averaging their token losses. Use one AdamW update per rollout, a two-step warm-up from half the peak rate to the peak, then a constant rate. Keep ratio clipping at 0.8–1.2 and gradient clipping at 1.0.
- **Execution.** Colocate sampling and learning on one A10 per candidate, with CPU verification, length-sorted microbatches of 16 and total answer limits of 256, 311, 335 and 768 tokens for zero, low, medium and high thinking budgets.

## How we will compare runs

**Validation protocol.** Freeze all 250 existing validation questions (167 Gretel, 83 Shop SQL). Evaluate each under all four budgets with one greedy answer per combination. That gives 1,000 answers per evaluation on 250 distinct questions. Score SFT-1 once under these same limits, then score each candidate halfway through training and at the end (updates 12 and 24). Keep validation out of training.

1. Rank candidates by **final validation execution accuracy**. This is the percentage of answers whose SQL returns the correct result. Compare against SFT-1 in percentage points and break results down by budget and source. Report missing judgments separately and compare the same scored examples across candidates.
2. Check **thinking-budget adherence** on the same outputs. Inspect truncations, formatting failures and changes in which questions the model gets right. A gain concentrated in one budget may conceal a regression in another.
3. Check **training stability** every update using reference KL, gradient norm, entropy, clipping, sampler agreement and verifier exclusions. Rescore the same tokens every fifth update to measure the change caused by one step. A low KL alone cannot establish good SQL accuracy.

If the ranking is close, inspect paired wins and losses and repeat the leading settings with another seed before declaring a winner. Prefer the existing setting if the evidence remains inconclusive. One pass screens candidates. A full four-pass cycle would test whether the advantage lasts.

## Expected resources and status

All seven candidates completed a full pass. Including the baseline and smoke check, the workers used about 2.21 A10-hours. The 15 validation evaluations covered 15,000 answers. Shared CPU verification and setup retries are separate.

## Reproduce the comparison

Use the repository virtual environment with a Modal profile that has access to the frozen data volume. Run from the repository root. Each command launches paid work. Keep the local launcher running through the CPU preparation and job submissions so it can collect results.

```sh
.venv/bin/modal run --detach -m RL.hyperparameter_search.run --stage lr
# After reviewing the three rates, use the chosen label.
.venv/bin/modal run --detach -m RL.hyperparameter_search.run --stage kl --selected LR3
.venv/bin/modal run --detach -m RL.hyperparameter_search.run --stage high
```

The CPU verifier checks all references before the GPU trials start. In the first stage a disposable copy scores SFT-1 and tests the nine-question update. Each candidate gets its own A10. In Modal, open the trial calls and look for lines beginning with `HP` followed by the candidate and completed update number. The CPU judge is shared within each stage.

The report reads local JSON in the order shown and writes `comparison.html` and `paired.json` beside the baseline. Use your own run directories for a repeat.

```sh
lr=artifacts/rl/hyperparameter_search/20261230-041546-lr
kl=artifacts/rl/hyperparameter_search/20261230-044353-kl
.venv/bin/python -m RL.hyperparameter_search.report "$lr/SFT.json" "$lr"/LR*.json "$kl"/KL*.json artifacts/rl/hyperparameter_search/20261230-051133-high/LR*.json
```

### Investigate reward and answer length

The separate `investigation.html` compares the three highest rates at β = 0.01. Switch between raw updates and trailing five-update averages. The last nine-question batch appears only in the raw view. The validation table counts answers that met the thinking budget but failed SQL verification.

```sh
lr=artifacts/rl/hyperparameter_search/20261230-041546-lr
high=artifacts/rl/hyperparameter_search/20261230-051133-high
.venv/bin/python -m RL.hyperparameter_search.investigate "$lr/LR3.json" "$high/LR4.json" "$high/LR5.json"
```
