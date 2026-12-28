# SFT-2: target-domain adaptation

## Question

Can database-disjoint supervised adaptation establish execution competence for GRPO while 20% screened replay preserves old SQL and thinking-budget control?

## Prediction

Before measurement: target parseability and execution correctness should improve; replay may reduce forgetting. No improvement is assumed from a smoke test.

## Controlled settings

- Run status: **completed**.
- Original checkpoint: `/vol/sft/runs/qwen-filtered-high-token-share-8m-20261215-v1/latest.pt`, SHA256 `bc484093a142eb2ec6fcefff2766afcfbb746f593a1383cfc8730e64a508d4ff`; original weights/config are unchanged.
- Frozen split: 1,358 adaptation examples, 906 GRPO-exclusive examples and 219 unchanged validation examples. One of the 2,265 eligible source training questions overlaps validation and is quarantined only in this experiment.
- Database, normalized schema and normalized question identities are disjoint across adaptation, GRPO-exclusive and fixed validation sets.
- 80% adaptation / 20% replay by example presentations, not input tokens. One complete adaptation pass per epoch, at most 3 epochs.
- Screened replay: {'zero': 37, 'low': 42, 'medium': 39, 'high': 37}; 31 needs-review labels retained only without any concrete incorrect aspect in cached judgments. No new JEV audit.
- Fresh AdamW, peak LR 2e-5, weight decay 0.01, default betas (0.9, 0.999), 3% warmup then cosine over the fixed 3-epoch plan; gradient clipping 1.
- Two A10 GPUs, DDP, BF16 autocast with FP32 parameters/Adam state, global batch 16 examples, microbatch 2 per rank and accumulation. Completion-only token-mean CE including actual EOS; prompts/padding masked.
- No synthetic reasoning. Adaptation is zero-thinking; replay preserves existing zero/low/medium/high responses.
- Original-domain panel: 32 archived SQL questions matched across four budgets. Medium changes only the request using the production formatter; all fixture/reference bytes remain archived. Historical MySQL scorer retained.
- Target evaluation: all 219 eligible validation prompts, greedy plus 8 independent T=1/top_p=1/top_k=-1 draws, 1,536-token cap subject to context. Compatible baseline stochastic validation outputs reused.
- vLLM 0.11.0, paged KV, 64 active sequences/GPU, chunked prefill and prefix caching, two independent replicas. Native FP32/BF16 prefix parity required for every export.
- Offline JSONL logging; W&B is not required. No GRPO launched.

## Measured results

| Epoch | Validation greedy | Sampled pass@1 | pass@4 | pass@8 | Fully scored groups | Sampled SQL parseability | Truncation |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.00% | 0.06% | 0.23% | 0.46% | 219/219 | 5.37% | 0.40% |
| 1 | 12.33% | 4.59% | 9.75% | 11.93% | 218/219 | 71.75% | 0.34% |
| 2 | 10.05% | 5.39% | 10.89% | 13.76% | 218/219 | 75.17% | 0.17% |
| 3 | 10.50% | 5.45% | 11.42% | 14.68% | 218/219 | 75.68% | 0.11% |

Sampled pass@k above uses completely scored groups only; an unavailable native reward is never silently scored as wrong. Exact matched-prompt comparisons and all 219-prompt lower/upper bounds are in `paired-and-missing-outcome-analysis.json`. The bounds describe missing outcomes, not statistical confidence.

Archived results use a separate fixed 128-prompt panel and historical scoring; they are not comparable to a previously reported full-panel percentage.

| Epoch | Budget | Historical accuracy | SQL parseability | Format adherence | Length adherence |
|---|---|---:|---:|---:|---:|
| 0 | zero | 53.12% | 100.00% | 100.00% | 100.00% |
| 0 | low | 65.62% | 100.00% | 100.00% | 71.88% |
| 0 | medium | 65.62% | 100.00% | 100.00% | 75.00% |
| 0 | high | 65.62% | 96.88% | 100.00% | 100.00% |
| 1 | zero | 59.38% | 96.88% | 100.00% | 100.00% |
| 1 | low | 62.50% | 100.00% | 100.00% | 71.88% |
| 1 | medium | 62.50% | 100.00% | 100.00% | 71.88% |
| 1 | high | 71.88% | 96.88% | 100.00% | 100.00% |
| 2 | zero | 59.38% | 100.00% | 100.00% | 100.00% |
| 2 | low | 59.38% | 96.88% | 100.00% | 78.12% |
| 2 | medium | 68.75% | 93.75% | 100.00% | 78.12% |
| 2 | high | 59.38% | 90.62% | 100.00% | 100.00% |
| 3 | zero | 62.50% | 100.00% | 100.00% | 100.00% |
| 3 | low | 53.12% | 100.00% | 100.00% | 78.12% |
| 3 | medium | 65.62% | 96.88% | 100.00% | 71.88% |
| 3 | high | 59.38% | 93.75% | 100.00% | 100.00% |

### GRPO-exclusive profile

| Epoch | Groups | pass@1 | pass@4 | pass@8 | Mixed groups | Correct-count histogram(0–8) |
|---|---:|---:|---:|---:|---:|---|
| 0 | 64 | 0.00% | 0.00% | 0.00% | 0.0% | {'0': 64, '1': 0, '2': 0, '3': 0, '4': 0, '5': 0, '6': 0, '7': 0, '8': 0} |
| 1 | 64 | 4.69% | 9.42% | 10.94% | 10.9375% | {'0': 57, '1': 1, '2': 2, '3': 0, '4': 3, '5': 0, '6': 0, '7': 1, '8': 0} |

| Epoch | Difficulty | Groups | Mixed groups | Sampled pass@1 | pass@8 | SQL parseability |
|---|---|---:|---:|---:|---:|---:|
| 0 | easy | 35 | 0.00% | 0.00% | 0.00% | 6.79% |
| 0 | medium | 19 | 0.00% | 0.00% | 0.00% | 5.92% |
| 0 | hard | 10 | 0.00% | 0.00% | 0.00% | 3.75% |
| 1 | easy | 35 | 14.29% | 7.50% | 14.29% | 82.86% |
| 1 | medium | 19 | 10.53% | 1.97% | 10.53% | 42.76% |
| 1 | hard | 10 | 0.00% | 0.00% | 0.00% | 17.50% |

Experiment runtime in the resumed 90-minute window: 47.8 minutes. Fixed deadline: 2026-12-28 11:01:05 UTC (16:31:05 IST).

## Explanation

Best evaluated SFT-2 checkpoint: epoch 1, saved to `best.pt`. Selection prioritizes target greedy correctness, then sampled pass@1, while recording original-domain deterioration.
Matched target greedy accuracy change: +12.33 percentage points. This comparison keeps prompts, references, eligibility, decoding and verifier fixed.
Greedy SQL parseability changed from 7.31% to 91.78%; truncation changed from 27.85% to 1.37%.
Remaining greedy grounding errors: 29 missing-table errors and 103 missing-column errors; 18 unparseable responses have unknown grounding. More native name errors can become visible after syntax improves; raw error counts alone do not establish that grounding worsened.
On the same 219 validation questions, 27 greedy answers changed from wrong to correct and 0 changed from correct to wrong.

| Archived budget | Correct→wrong | Wrong→correct | Scored pairs |
|---|---:|---:|---:|
| zero | 1 | 3 | 32 |
| low | 4 | 3 | 32 |
| medium | 5 | 4 | 32 |
| high | 4 | 6 | 32 |

Matched sampled comparison on the same 218 fully scored prompts:

| Metric | Original SFT | Selected SFT-2 | Full 219-prompt SFT-2 bounds |
|---|---:|---:|---:|
| pass@1 | 0.06% | 4.59% | 4.57%–4.62% |
| pass@4 | 0.23% | 9.75% | 9.71%–9.93% |
| pass@8 | 0.46% | 11.93% | 11.87%–12.33% |

There are 1 unavailable sampled rewards in the selected validation result. Raw records identify the cause; the table does not fabricate a binary outcome.
Mixed-group heuristic recommendation: **consider a competence-based curriculum**. These thresholds are experimental heuristics, not guarantees.
The improvement establishes some binary correctness signal, but most groups still contain eight wrong answers. A bounded competence-based GRPO pilot is more justified than a broad full-pool run. Keep training within the 906 GRPO-exclusive records and keep all 219 validation examples independent; do not reuse the 1,358 adaptation examples as purportedly unseen RL data.
No profiled hard group produced a correct sample. Hard prompts currently provide no measured within-group binary reward contrast. Difficulty labels alone are not a competence oracle: even the easy-bin mixed-group frequency remains below 20% in this small profile.
Plausible interpretation: supervised target-domain examples teach the schema/query syntax and complete-answer pattern that the initializer lacked on these inputs. Residual table/column grounding and result mismatches remain the main observed bottlenecks. These observations do not isolate a causal contribution from replay, LR, database complexity or token weighting; there was no no-replay control arm.
Lower training CE did not imply monotonically better greedy validation accuracy: later epochs did not beat epoch 1 under the predeclared selection rule. This is consistent with diminishing transfer or overfitting, but one seed cannot establish the cause.

## Limitations

- One seed, a small original-domain panel and finite fixtures limit generalization claims. Exact fixture-result equality is not a universal semantic proof.
- The archived panel has 32 distinct questions under four budgets, not 128 independent questions. Per-budget accuracy changes in steps of 3.125 percentage points; small changes should not be treated as statistically significant.
- Replay uses 155 cached-screened examples with replacement, including 31 conditional judgments; this is a deliberately limited preservation set, not a newly audited full SFT corpus.
- Schema grounding reports native missing-table/column errors; malformed SQL has unknown grounding, rather than being counted as grounded.
- No external test results were used for selection. Global historical pretraining overlap coverage remains incomplete.
- Available committed allocation summaries total 2437.6 A10-GPU seconds. Additional setup/interrupted calls and provider startup/idle billing may be absent; this is not the total invoice. Exact billed cost was not retrieved.
- Logged GPU component only: approximately $0.67 at $0.000275/A10-second, checked 2026-12-28 against [Modal pricing](https://modal.com/pricing). CPU/RAM and unrecorded allocations are additional.

## Next experiment

Review target correctness, matched GRPO-exclusive mixed groups, and all four archived budget metrics before authorizing GRPO. No RL training starts automatically.

## Artifacts

Persistent volume `sqlgen-sft-data`, workspace `rl-exp`: `/vol/sft/target_domain_adaptation/sft2-20261228-v2`.

- `manifest.json`, `adaptation.json`, `grpo-exclusive.json`, `validation.json`, `quarantined-overlap.json`, checksum-bound tokenized files and epoch plans.
- `smoke-{1,2}gpu/`: actual losses, rank data hashes, exact post-update parameter hashes and checkpoint reload results.
- `epoch-N/checkpoint.pt`, `history.jsonl`, `result.json`, `gpu-allocation.json`; `best.pt`/`best.json` after a complete evaluation.
- `evaluation-N/{eval,profile}/`: raw rollout IDs/text, per-rollout native judgments, histograms, difficulty metrics, timings and parity records.
- `training-loss.png`, `learning-rate.png`, `summary.json`, `state.json`, `Takeaways.md`.
- `checkpoint-integrity.json`: original initializer identity, exact saved tensor/file hashes, 107/214/321-update checkpoints and selected-copy verification.
- `split-id-index.json`: explicit adaptation/GRPO-exclusive/validation ID allowlists and source checksums for future samplers.
- `paired-and-missing-outcome-analysis.json`: paired transitions, matched sampled cohorts, unavailable records and full-population pass@k bounds.
- Initial coordinator: [Modal run](https://modal.com/apps/rl-exp/main/ap-kWxpuI23u472Shs7EfHIU9). Its input was cancelled during epoch 1 evaluation; both child inference shards completed and their outputs were reused.
- Resumed coordinator: [Modal run](https://modal.com/apps/rl-exp/main/ap-XawRGXivGi5FtMtTiOxewJ). No completed training epoch or inference batch was regenerated on resume.
- Existing frozen source release, validation/test records and original SFT checkpoint are not overwritten.
