# Synthetic SQL preference pilot

## Question and prediction

Can contrastive training on verified synthetic mistakes raise the probability of correct SQL on both held-out business sources? The starting policy is the selected 192-prompt on-policy distillation checkpoint at step 8. Its prior full validation pass@1 was 27.39%, with 36.98% on Gretel and 7.94% on Shop SQL. The hypothesis is that a direct loss on the correct answer raises its likelihood and that plausible wrong answers supply a contrast on the SQL decision. A preference margin increase alone is insufficient evidence of execution gains.

## Dataset and contamination controls

- Generate 192 distinct synthetic tasks, 96 Gretel-style single-table business tasks and 96 Shop-style commercial tasks. The domains, SQL identifiers, fixture data, and question text were newly authored. There are 24 synthetic domains across three compact schema layouts and 21 abstract SQL shapes. Real Gretel and Shop SQL questions were used to measure error families and for exclusion checks. Training uses the synthetic cases only.
- Shared decisions include predicate coverage, exact bounds, schema grounding, and aggregation. The single-table group also covers grouping grain, HAVING, Boolean scope, date windows and ranking. The commercial group adds join keys, distinct entity counts, existence predicates, calendar anchors, and group and rank controls.
- Each task has the same prompt, thinking budget, and preceding reasoning tokens for both answers. The rejected answer is a plausible executable change to the verified SQL. Training masks the supplied reasoning and both role headers. The loss begins with SQL and includes the closing tag and EOS. This is one controlled answer pair per task.
- Use 48 training pairs per original budget. Each optimizer batch draws two pairs from each source-style and budget cell. The four reasoning budgets retain the original SFT ceilings and prompt serialization.
- Check 3,424 protected records, including the 1,481 frozen training rows, 250 frozen validation questions, staged and official Shop SQL files, and prior distillation payloads. Compare IDs, normalized wording, literal-masked questions and SQL, all four prompt-token variants, schema and database identities, and wording overlap with renamed SQL shapes. An extra check screens the rejected SQL templates against both frozen splits. No selected cases matched under these checks. Common SQL operations are intentionally present on both sides of the split.
- Native MySQL agreed with the independent Python oracles in all 384 task–fixture checks across 72 populated databases. Each question used two variants, and every executable rejected query returned a different result on both. The first fixture check identified hidden ordering keys in six ranking tasks. The final questions explicitly request the rank field alongside the row identifier so the comparator can verify both ordering keys.

## Training and evaluation settings

- Take one pass over the 192 preference pairs in 12 AdamW updates on one A10. Use learning rate `1e-5`, beta `0.1`, chosen token-averaged NLL weight `0.5`, batch size 16 and learner microbatch 4. The DPO reference is the unmodified step-8 policy. Cache its answer log probabilities before any update. Save a bounded one-update checkpoint, then steps 4, 8 and 12.
- Compare final step 12 to archived step 8 and original SFT-1. Use the same 250 frozen GRPO validation questions under all four budgets, the same eight temperature-1 samples per prompt and seeds, and the typed native MySQL verifier. The training worker receives the synthetic dataset and the validated holdout digest. A separate validation worker reads the full holdout panel after training.
- Analyze pass@1/4/8, mixed groups, parseability and truncation, per source and budget. Compare on common fully scored prompt groups. Question-cluster bootstrap resamples dependent budget variants together, stratified by source. It represents within-holdout variation under one set of rollout seeds.

## Artifacts

The frozen dataset, fixtures, native MySQL receipt, checkpoints, scores, and final metrics are saved under `sqlgen-sft-data:/sft/runs/sft1-step8-sql-preference-v1/`. Local copies are under `artifacts/rl/sql-preference-pilot/`. `train.jsonl` has the `prompt`, `chosen`, and `rejected` text fields plus the exact model token IDs. The native fixture payload is `experiment.json`. For an inference-only retry, run `modal run --env main -m RL.preference_sql.run --evaluation-only` with `SQLGEN_PREFERENCE_PAYLOAD` set to that payload.

[Modal pilot](https://modal.com/apps/rl-exp/main/ap-xZ5lgFn64PKYjxZsV0DRzE)
## Measured results

All 12 planned updates completed. The learner used a peak PyTorch allocation of 1.92 GiB. The final checkpoint is `/vol/sft/runs/sft1-step8-sql-preference-v1/step-12.pt`.

On the exact training pairs, the verified response gained more mean log-probability per token than the rejected response in each style. The mean chosen-minus-rejected sum increased in both styles. Both sides gained probability on these near-miss pairs. The frozen holdout measured transfer separately.

| Style | Chosen log probability per token, before → after | Rejected log probability per token, before → after | Preference margin gain, summed nats |
| --- | ---: | ---: | ---: |
| Gretel-style | -1.319 → -0.938 | -1.408 → -1.150 | +4.54 |
| Shop-style | -1.537 → -1.074 | -1.549 → -1.270 | +9.11 |

The final checkpoint generated all 8,000 responses. The before/after comparison uses 996 of the 1,000 groups with a complete native verdict for every rollout under every compared checkpoint. Persistent SQL parser errors account for the four unavailable group comparisons. The group identities and affected checkpoints are listed in the metrics JSON.

| Checkpoint | Pass@1 | Pass@4 | Pass@8 | Mixed | Parseable | Truncated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original SFT-1 | 26.63% | 45.78% | 53.41% | 487 (48.90%) | 83.18% | 0.25% |
| OPD step 8 initializer | 27.42% | 46.66% | 53.31% | 489 (49.10%) | 87.83% | 0.05% |
| Preference step 12 | 22.82% | 40.56% | 47.89% | 447 (44.88%) | 84.59% | 0.09% |

### Pass@1 and pass@8 by source

| Source | Groups | Step 8 pass@1 → preference | Step 8 pass@8 → preference | Question-bootstrap 95% interval for pass@1 delta |
| --- | ---: | ---: | ---: | ---: |
| Gretel | 668 | 36.98% → 31.40% | 68.71% → 63.17% | -7.90 to -3.35 pp |
| Shop SQL | 328 | 7.96% → 5.34% | 21.95% → 16.77% | -4.50 to -1.03 pp |

### Results by thinking budget

| Budget | Groups | Step 8 pass@1 → preference | Step 8 pass@8 → preference |
| --- | ---: | ---: | ---: |
| zero | 249 | 27.86% → 22.79% | 53.01% → 44.98% |
| low | 247 | 29.40% → 24.54% | 52.63% → 49.39% |
| medium | 250 | 27.00% → 22.10% | 54.80% → 48.80% |
| high | 250 | 25.45% → 21.85% | 52.80% → 48.40% |

### Held-out error-family slices

| Source and reference feature | Groups | Step 8 pass@1 → preference | Step 8 pass@8 → preference |
| --- | ---: | ---: | ---: |
| Shop SQL join | 125 | 2.80% → 0.80% | 13.60% → 5.60% |
| Shop SQL explicit date anchor | 96 | 1.95% → 1.95% | 5.21% → 5.21% |
| Gretel grouping or HAVING | 212 | 33.73% → 29.60% | 66.98% → 62.26% |
| Gretel aggregation | 560 | 38.93% → 33.37% | 71.43% → 66.07% |

These feature slices overlap. They provide evidence about performance on a question family, independent of which particular clause caused a wrong response.

## Explanation and limits

The observed changes against step 8 were -4.61 points in pass@1, -6.09 in pass@4, and -5.42 in pass@8. Within eight attempts 35 previously unsolved groups became solvable and 89 previously solvable groups became all-incorrect. The overall question-bootstrap 95% interval for the pass@1 change was −6.29 to −3.00 percentage points. The four thinking budgets all showed lower pass@1.

On Shop SQL, SQL parser rejections rose from 481 to 705 out of 2,624 matched outputs while the native wrong-result verdict fell from 667 to 450. More responses stopped at parsing. On Gretel, unknown-column verdicts rose from 569 to 720 and native wrong results rose from 2,036 to 2,154 out of 5,344 matched outputs. These are changes in the first verifier verdict, so some outputs can have additional errors. The largest measured target-family drop was on the Shop SQL reference-join slice.

This single training arm mixes the preference loss with a chosen-answer NLL term. The chosen-only and DPO-only controls would be needed to attribute any transfer difference. The new synthetic domains share SQL skills with the validation sources. Our lexical and structural checks measure specific kinds of overlap and cannot prove general semantic independence. The fixture sensitivity check measures the two supplied populations per question.

## Next experiment

Keep the original OPD step-8 checkpoint as the working baseline. The preference checkpoint and paired analysis are saved for diagnosis. A matched chosen-only or DPO-only arm could isolate the source of the regression in a future experiment.

Both focused loss tests passed. The local full-suite run had the same 16 failures and errors as unmodified main, including missing plotting dependencies and sandboxed distributed and HTTP tests.

The initial validation launch encountered an uninitialized Modal method handle. The inference-only recovery used the committed step-12 checkpoint. A preemption stopped the first recovery after 256 scored prompts. The next invocation resumed those committed shards without additional training.

[Training app](https://modal.com/apps/rl-exp/main/ap-xZ5lgFn64PKYjxZsV0DRzE)

[Validation app](https://modal.com/apps/rl-exp/main/ap-gZzwWD0nmHFP272EZCRmt7)
