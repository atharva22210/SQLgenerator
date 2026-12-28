# SFT-3: Easy/Medium Curriculum Adaptation

## Question

Does concentrating new-domain adaptation on easy/medium queries improve held-out execution and mixed-reward signal compared with SFT-2, while replay preserves old-domain behavior?

## Prediction

Before measurement: excluding hard examples may improve approachable query competence and completion reliability. Repeated medium examples may also overfit; neither improvement nor GRPO readiness is assumed.

## Controlled settings

- Status: **completed**.
- Unchanged SFT-1 initializer: `/vol/sft/runs/qwen-filtered-high-token-share-8m-20261215-v1/latest.pt`; SHA256 `bc484093a142eb2ec6fcefff2766afcfbb746f593a1383cfc8730e64a508d4ff`. Fresh optimizer; no SFT-2 or collapsed-distillation weights initialize training.
- Exact filtered counts: {'adaptation': 1017, 'grpo-exclusive': 742, 'validation': 219, 'replay': 155, 'hard_reserve': 505}; difficulty: {'adaptation': {'easy': 911, 'medium': 106}, 'grpo-exclusive': {'easy': 696, 'medium': 46}, 'validation': {'easy': 158, 'medium': 61}}.
- Hard reserve: {'adaptation': 341, 'grpo-exclusive': 164}. Database/schema/question identities remain disjoint; source release and validation/test files are untouched.
- Sample56% easy /24% medium /20% screened replay by example draws, with replacement. Each100 draws has that source mix; replay budgets are balanced in four-draw blocks. Actual input-token shares are measured separately.
- Reused screened replay budgets: {'zero': 37, 'low': 42, 'medium': 39, 'high': 37}. 31 conditional cached judgments remain a limitation. No JEV/reference validation or tokenization was repeated.
- AdamW peak2e-5, betas0.9/0.999, eps1e-8, weight decay0.01, clip1. Two A10 GPUs, synchronous DDP, BF16 autocast with FP32 weights/optimizer; global batch16, microbatch2/rank, accumulation and global completion-token normalization.
- Token budget≤6M additional; frozen plan totals 5,999,922. 180K-token linear warmup then cosine decay to6M. Input accounting: Full nonpadding prompt+assistant+true EOS per presentation across ranks; padding excluded; CE only assistant targets.
- Checkpoints at the first complete optimizer update crossing each500K boundary; final whole-example update stays within6M. Pause/resume preserves Adam moments, per-rank RNG, draw plan and token schedule.
- Greedy validation219 and archived128 every500K; eight T=1 samples per validation prompt every1M. Native MySQL verifier unchanged. Archived32 questions×4 budgets retain their historical MySQL comparator and are reported separately.
- vLLM0.11, independent A10 replicas, KV/prefix caching, chunked prefill,64 active sequences,4096 context,1536 response cap. Native/export four-token parity is checked before inference.
- Select highest completely scored target greedy accuracy; earlier checkpoint wins ties. Stop nonfinite loss/gradients immediately, or after three greedy checks≥2pp below best.90-minute cloud deadline reserves final profiling/report time.
- Final profile: fixed128 unseen GRPO-exclusive records,90 easy/38 medium; n8 T1 zero-thinking. SFT-2 and selected SFT-3 use identical IDs, seeds and protocol. This stratified profile is not a natural-pool weighted estimate.

## Measured results

| Checkpoint | Target greedy | Sampled pass@1 | pass@4 | pass@8 | Fully scored sampled groups | Greedy parseability | Greedy truncation |
|---|---:|---:|---:|---:|---:|---:|---:|
| SFT-1 | 0.00% | 0.06% | 0.23% | 0.46% | 219 | 7.31% | 27.85% |
| SFT-2 best | 12.33% | 4.59% | 9.75% | 11.93% | 218 | 91.78% | 1.37% |
| SFT-3 500,681 tokens | 10.05% | pending | pending | pending | 0 | 94.52% | 1.83% |
| SFT-3 1,001,460 tokens | 9.13% | 4.01% | 9.28% | 12.39% | 218 | 90.41% | 3.20% |
| SFT-3 1,502,334 tokens | 9.59% | pending | pending | pending | 0 | 93.61% | 2.28% |
| SFT-3 2,007,379 tokens | 12.33% | 6.45% | 12.97% | 15.53% | 219 | 95.89% | 2.74% |
| SFT-3 2,509,346 tokens | 11.42% | pending | pending | pending | 0 | 94.98% | 2.28% |
| SFT-3 3,005,629 tokens | 12.79% | 7.05% | 13.81% | 16.51% | 218 | 92.24% | 2.74% |
| SFT-3 3,500,759 tokens | 14.61% | pending | pending | pending | 0 | 95.89% | 1.83% |
| SFT-3 4,003,506 tokens | 15.07% | 7.99% | 14.62% | 17.35% | 219 | 95.43% | 1.37% |
| SFT-3 4,505,159 tokens | 13.70% | pending | pending | pending | 0 | 95.89% | 1.37% |
| SFT-3 5,001,287 tokens | 13.70% | 7.68% | 14.25% | 17.43% | 218 | 95.43% | 1.37% |
| SFT-3 5,501,828 tokens | 14.61% | pending | pending | pending | 0 | 94.52% | 1.37% |
| SFT-3 5,999,922 tokens | 15.07% | 8.03% | 14.68% | 17.89% | 218 | 94.52% | 1.83% |

Sampled pass@k uses the unbiased eight-draw subset estimator on fully scored groups. Unavailable infrastructure outcomes are not mistakes; counts and full-population bounds are saved in `paired-analysis.json`.500K-only checks deliberately omit sampled evaluation.

| Checkpoint | Budget | Original-domain accuracy | Format adherence | Length adherence |
|---|---|---:|---:|---:|
| SFT-2 best | zero | 59.38% | 100.00% | 100.00% |
| SFT-2 best | low | 62.50% | 100.00% | 71.88% |
| SFT-2 best | medium | 62.50% | 100.00% | 71.88% |
| SFT-2 best | high | 71.88% | 100.00% | 100.00% |
| SFT-1 | zero | 53.12% | 100.00% | 100.00% |
| SFT-1 | low | 65.62% | 100.00% | 71.88% |
| SFT-1 | medium | 65.62% | 100.00% | 75.00% |
| SFT-1 | high | 65.62% | 100.00% | 100.00% |
| SFT-3 500,681 tokens | zero | 53.12% | 100.00% | 100.00% |
| SFT-3 500,681 tokens | low | 62.50% | 100.00% | 68.75% |
| SFT-3 500,681 tokens | medium | 65.62% | 100.00% | 75.00% |
| SFT-3 500,681 tokens | high | 65.62% | 100.00% | 100.00% |
| SFT-3 1,001,460 tokens | zero | 59.38% | 100.00% | 100.00% |
| SFT-3 1,001,460 tokens | low | 62.50% | 100.00% | 81.25% |
| SFT-3 1,001,460 tokens | medium | 59.38% | 96.88% | 68.75% |
| SFT-3 1,001,460 tokens | high | 56.25% | 96.88% | 96.88% |
| SFT-3 1,502,334 tokens | zero | 59.38% | 100.00% | 100.00% |
| SFT-3 1,502,334 tokens | low | 59.38% | 100.00% | 71.88% |
| SFT-3 1,502,334 tokens | medium | 68.75% | 100.00% | 75.00% |
| SFT-3 1,502,334 tokens | high | 65.62% | 100.00% | 100.00% |
| SFT-3 2,007,379 tokens | zero | 68.75% | 100.00% | 100.00% |
| SFT-3 2,007,379 tokens | low | 59.38% | 100.00% | 81.25% |
| SFT-3 2,007,379 tokens | medium | 68.75% | 100.00% | 75.00% |
| SFT-3 2,007,379 tokens | high | 68.75% | 100.00% | 100.00% |
| SFT-3 2,509,346 tokens | zero | 65.62% | 100.00% | 100.00% |
| SFT-3 2,509,346 tokens | low | 62.50% | 100.00% | 75.00% |
| SFT-3 2,509,346 tokens | medium | 56.25% | 100.00% | 78.12% |
| SFT-3 2,509,346 tokens | high | 59.38% | 100.00% | 100.00% |
| SFT-3 3,005,629 tokens | zero | 68.75% | 100.00% | 100.00% |
| SFT-3 3,005,629 tokens | low | 62.50% | 96.88% | 68.75% |
| SFT-3 3,005,629 tokens | medium | 65.62% | 100.00% | 78.12% |
| SFT-3 3,005,629 tokens | high | 68.75% | 100.00% | 100.00% |
| SFT-3 3,500,759 tokens | zero | 68.75% | 100.00% | 100.00% |
| SFT-3 3,500,759 tokens | low | 62.50% | 100.00% | 65.62% |
| SFT-3 3,500,759 tokens | medium | 65.62% | 100.00% | 78.12% |
| SFT-3 3,500,759 tokens | high | 65.62% | 100.00% | 100.00% |
| SFT-3 4,003,506 tokens | zero | 71.88% | 100.00% | 100.00% |
| SFT-3 4,003,506 tokens | low | 62.50% | 100.00% | 68.75% |
| SFT-3 4,003,506 tokens | medium | 56.25% | 100.00% | 75.00% |
| SFT-3 4,003,506 tokens | high | 65.62% | 100.00% | 100.00% |
| SFT-3 4,505,159 tokens | zero | 71.88% | 100.00% | 100.00% |
| SFT-3 4,505,159 tokens | low | 59.38% | 100.00% | 71.88% |
| SFT-3 4,505,159 tokens | medium | 59.38% | 100.00% | 75.00% |
| SFT-3 4,505,159 tokens | high | 65.62% | 100.00% | 100.00% |
| SFT-3 5,001,287 tokens | zero | 71.88% | 100.00% | 100.00% |
| SFT-3 5,001,287 tokens | low | 59.38% | 100.00% | 71.88% |
| SFT-3 5,001,287 tokens | medium | 59.38% | 100.00% | 71.88% |
| SFT-3 5,001,287 tokens | high | 59.38% | 100.00% | 100.00% |
| SFT-3 5,501,828 tokens | zero | 68.75% | 100.00% | 100.00% |
| SFT-3 5,501,828 tokens | low | 59.38% | 100.00% | 71.88% |
| SFT-3 5,501,828 tokens | medium | 59.38% | 100.00% | 75.00% |
| SFT-3 5,501,828 tokens | high | 56.25% | 100.00% | 100.00% |
| SFT-3 5,999,922 tokens | zero | 75.00% | 100.00% | 100.00% |
| SFT-3 5,999,922 tokens | low | 59.38% | 100.00% | 71.88% |
| SFT-3 5,999,922 tokens | medium | 56.25% | 100.00% | 71.88% |
| SFT-3 5,999,922 tokens | high | 56.25% | 100.00% | 100.00% |

| Profile | Difficulty | Groups | pass@1 | pass@4 | pass@8 | Mixed groups | Histogram0–8 |
|---|---|---:|---:|---:|---:|---:|---|
| SFT-2 best | all | 128 | 4.98% | 9.40% | 10.94% | 10.16% | {'0': 114, '1': 2, '2': 4, '3': 1, '4': 3, '5': 1, '6': 1, '7': 1, '8': 1} |
| SFT-2 best | easy | 90 | 5.69% | 9.81% | 11.11% | 10.00% | {'0': 80, '1': 1, '2': 3, '3': 0, '4': 2, '5': 1, '6': 1, '7': 1, '8': 1} |
| SFT-2 best | medium | 38 | 3.29% | 8.42% | 10.53% | 10.53% | {'0': 34, '1': 1, '2': 1, '3': 1, '4': 1, '5': 0, '6': 0, '7': 0, '8': 0} |
| SFT-3 4,003,506 tokens | all | 128 | 6.64% | 12.15% | 15.62% | 14.06% | {'0': 108, '1': 7, '2': 4, '3': 1, '4': 1, '5': 2, '6': 1, '7': 2, '8': 2} |
| SFT-3 4,003,506 tokens | easy | 90 | 6.67% | 11.10% | 13.33% | 11.11% | {'0': 78, '1': 3, '2': 2, '3': 1, '4': 1, '5': 1, '6': 1, '7': 1, '8': 2} |
| SFT-3 4,003,506 tokens | medium | 38 | 6.58% | 14.66% | 21.05% | 21.05% | {'0': 30, '1': 4, '2': 2, '3': 0, '4': 0, '5': 1, '6': 0, '7': 1, '8': 0} |

## Explanation

Selected checkpoint: stage8, 4,003,506 additional tokens, `best.pt`. Greedy change versus SFT-2: +2.74pp.
Remaining greedy errors: {'invalid_table': 29, 'invalid_column': 93, 'static_checks_unknown_for_unparseable': 10}; failure categories: {'null': 33, 'execution_result_mismatch': 51, 'mysql_error_1146': 29, 'mysql_error_1054': 93, 'mysql_parse_error': 7, 'missing_or_multiple_final_sql': 3, 'unauthorized_database_reference': 2, 'mysql_error_1140': 1}. Parseability alone does not establish correctness.
Matched correct→wrong and wrong→correct transitions versus SFT-1, by old thinking budget, are in `paired-analysis.json`; net accuracy can hide forgetting.
Actual final input-token shares: {'replay': 0.060786, 'easy': 0.631873, 'medium': 0.30734}. Example presentations: {'replay': 2049, 'easy': 5734, 'medium': 2464}; maximum individual repeat count: 35.
GRPO readiness heuristic: **insufficient mixed-reward signal for a broad GRPO launch**. Twenty percent mixed groups is a diagnostic threshold, not proof of learning success. No GRPO was launched.
Matched128-prompt mixed-group frequency: SFT-2 10.16% → SFT-3 14.06%.
Interpret the token-wise curves jointly: lower training CE with stagnant/falling held-out correctness is consistent with memorization or insufficient transfer. This single arm cannot isolate the effect of removing hard data from the changed number of repeated easy/medium presentations.

## Limitations

- One seed; finite populated fixtures; execution equality is not universal semantic proof. Difficulty uses the existing frozen rubric, not a newly inferred complexity scale.
- Validation has158 easy/61 medium; final profile90/38; results do not establish hard-query competence. All505 hard records are reserved.
- Archive32 distinct questions are repeated across four budgets; per-budget accuracy moves in3.125pp increments. No causal claim or statistical significance is implied by small changes.
- Existing historical/pretraining overlap coverage and conditional replay screening limitations carry over from SFT-2.
- Logged allocation time: 5477.7 A10 GPU-seconds. CPU/RAM/startup/idle and any interrupted unlogged allocation are additional. Exact billed cost was not retrieved.

## Next experiment

Review validation, paired forgetting, repetition and the matched reward histogram before explicitly authorizing GRPO. Do not automatically launch it.

## Artifacts

Workspace `rl-exp`, volume `sqlgen-sft-data`, root `/vol/sft/easy_medium_curriculum/sft3-20261228-v1`.
- `manifest.json`, filtered split JSONs, `split-id-index.json`, `difficulty-bins.json`, `hard-reserve.json`, reused tokenized pools and frozen `epoch-plans.json`.
- `epoch-N/checkpoint.pt`, `history.jsonl`, `result.json`, `gpu-allocation.json`; `best.pt` and checksum-bound `best.json`.
- `evaluation-N/{eval,profile}/rollouts.jsonl`, `metrics.json`, exact-request native judgment caches, raw inference batches and parity records.
- `training-curve.jsonl`, `validation-curve.json`, `token-curves.png`, `paired-analysis.json`, `summary.json`, `state.json`, `implementation.json`, `Takeaways.md`.
- Historical baselines are copied from `/vol/sft/target_domain_adaptation/sft2-20261228-v2`; original experiment artifacts and checkpoints remain untouched.

## Saved-prediction and exposure audit


Matched greedy transitions versus SFT-2 across all219 prompts: {'wrong_to_correct': 15, 'wrong_to_wrong': 177, 'correct_to_wrong': 9, 'correct_to_correct': 18}.

| Difficulty | Prompts | SFT-2 correct | SFT-3 correct | SFT-3 failure categories |
|---|---:|---:|---:|---|
| easy | 158 | 25 | 32 | {'matched': 32, 'execution_result_mismatch': 36, 'mysql_error_1146': 22, 'mysql_parse_error': 5, 'mysql_error_1054': 58, 'missing_or_multiple_final_sql': 3, 'mysql_error_1140': 1, 'unauthorized_database_reference': 1} |
| medium | 61 | 2 | 1 | {'mysql_error_1054': 35, 'execution_result_mismatch': 15, 'mysql_error_1146': 7, 'mysql_parse_error': 2, 'unauthorized_database_reference': 1, 'matched': 1} |

### What changed, and what still fails

Relative to SFT-2, 15 target greedy answers became correct and 9 previously correct answers became wrong. The net gain therefore hides regressions.
In the saved city/county example (`spiderman:031bffaf`), SFT-2 returned only city names; SFT-3 correctly joined `city` to `county_public_safety` and returned both names. In the Alex-name example (`spiderman:06b44df3`), SFT-2 correctly copied `%Alex%`, while SFT-3 corrupted the literal into an unterminated string. The course-code example (`spiderman:0327cc7c`) remained wrong: both models chose the wrong table and corrupted `ACCT-211`. These are concrete query construction and copying failures; improving wrapper format alone cannot fix them.
Medium validation greedy correctness changed from 2/61 to 1/61, while easy changed from 25/158 to 32/158. Gains do not establish uniform improvement across database/difficulty slices.

On the original-domain panel, the largest accuracy drop versus SFT-1 was medium: 65.62% → 56.25%, with 6 correct→wrong and 3 wrong→correct transitions. Format adherence at the selected checkpoint remained100% in all four budgets. Preserved formatting is not the same as preserved query correctness; each budget has only32 questions, so uncertainty is substantial.

| Selected SFT-3 validation difficulty | Fully scored sampled groups | pass@1 | pass@4 | pass@8 |
|---|---:|---:|---:|---:|
| easy | 158 | 10.36% | 18.82% | 22.15% |
| medium | 61 | 1.84% | 3.75% | 4.92% |

Selected-checkpoint stochastic validation: 181/219 completely scored prompt groups had eight wrong answers; 0/219 had eight correct answers. Mixed-reward frequency was 17.35%.
This describes how concentrated success is: a better average score does not by itself establish that most prompts provide useful within-group binary reward contrast. Greedy accuracy and temperature-one sampling measure different decoding policies.

### Interpreting the matched Goldilocks result

Selected SFT-3: 108/128 all-wrong groups, 2/128 all-correct groups, and 18/128 mixed groups. All 1024 rewards were scored; unavailable=0.
Easy mixed frequency: 11.11% (90 groups); medium: 21.05% (38 groups). Dataset difficulty is not the same thing as model-specific reward usefulness.
The diagnostic intentionally sampled90 easy/38 medium, whereas the full GRPO pool has {'easy': 696, 'medium': 46}. Its natural-pool weighted mixed-frequency estimate is 11.73%. This is an estimate from the stratified sample, not another evaluation or evidence from all742 prompts.
Of the profiled responses, 620/1024 had native missing-table/column errors, SQL parseability was 74.12%, and truncation was 0.29%. The observed bottleneck is query grounding/correctness, rather than widespread response truncation.
The change is not a controlled causal test of removing hard examples: sampling repetitions, training-token budget and the LR schedule also differ from SFT-2. A small number of newly mixed groups is useful evidence of progress, not proof of broad GRPO readiness.

Recommendation: do not launch a broad uniform GRPO run from this result. If the team chooses to proceed, first review a bounded capability-focused pilot and its sampling cost; the medium slice has only38 measured groups and46 available records, so repeated sampling can overfit quickly. No curriculum or model weights were changed after seeing this profile.

### Approximately matched training-token comparisons

| SFT-2 input tokens | SFT-3 input tokens | SFT-2 greedy | SFT-3 greedy | Same fully scored sampled groups | SFT-2 pass@1 | SFT-3 pass@1 |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024,205 | 1,001,460 | 12.33% | 9.13% | 217 | 4.61% | 4.03% |
| 2,049,495 | 2,007,379 | 10.05% | 12.33% | 218 | 5.39% | 6.48% |
| 3,072,951 | 3,005,629 | 10.50% | 12.79% | 217 | 5.47% | 7.09% |

These token budgets are close, not identical. SFT-2 used epoch passes and a three-epoch LR schedule; SFT-3 uses replacement sampling and a 6M-token schedule. The comparison cannot causally isolate removal of hard examples.

### Actual exposure at the selected checkpoint

| Source | Pool | Unique seen | Presentations | Median repeats over pool | p90 repeats | Maximum repeats | Input-token share | Supervised-token share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | 911 | 900 | 3835 | 4.0 | 7.0 | 11 | 63.10% | 35.49% |
| medium | 106 | 106 | 1643 | 15.0 | 22.0 | 25 | 30.80% | 38.16% |
| replay | 155 | 155 | 1370 | 9.0 | 13.0 | 17 | 6.10% | 26.35% |

Actual selected-checkpoint replay budget presentations: {'low': 343, 'medium': 343, 'high': 342, 'zero': 342}.
The draw ratio is not the loss ratio: prompt tokens do not receive CE, while longer replay completions contribute more supervised tokens. This exposure table describes weighting; it does not prove which source caused an accuracy change.

`error-analysis.json` contains per-database outcomes and up to five examples per transition with full questions, references and both model responses. These records support inspection of remaining grounding, result and syntax failures without rerunning evaluation.

The preservation panel covers SQL questions across four thinking budgets. It does not measure the entire original SFT task distribution or establish preserved abstention behavior.

`checkpoint-integrity.json` verifies original initializer identity, every saved tensor/file hash, DDP replica agreement, Adam step counters and the selected exact copy. `repetition-statistics.json` derives actual input and supervision shares from checkpoint presentation counters. No model weights were changed by this audit.
