# Filtering high targets while keeping the original sampler

High-budget accuracy increased slightly, while overall original-prompt accuracy
stayed close to the unfiltered baseline. This single run does not establish a
reliable overall improvement from filtering.

## Question

Does the high-target filter help when we keep the historical mixture B sampling
algorithm? The earlier filtered run also changed sampling to token shares.

## Prediction

Removing unreliable targets might help, but losing useful examples could hurt.
No numerical improvement was predicted.

## Controlled settings

| Setting | Value |
| --- | --- |
| Starting model | Same pretrained initializer; fresh 8M-token SFT |
| What changes from original B | Retain only 7,454 audit-matching high traces |
| What stays eligible | 13,341 low traces; 13,208 medium traces; 39,754 direct answers; three 3,000-row abstention variants |
| Sampling | Original 95% SQL / 5% abstention example probabilities; 25% direct answers within SQL |
| Trace order | One shuffled retained trace list; direct answers sampled independently with replacement |
| Optimization | Muon 0.00424264; companion AdamW 0.000424264; hidden decay 0; eligible companion decay 0.01 |
| Budget / batch / schedule | 8M input tokens; 32,768 target; 3% warmup and cosine decay |
| Seed / GPU / clipping | 42 / one A10 / norm cap 1 |
| Evaluation | Same 3,637 frozen prompts, vLLM BF16 greedy decoding, 1,536-token cap and MySQL judge |

No prompts, caps, token IDs or saved source datasets were rewritten. Exposure
counters add no RNG draws. The two-update smoke is separate; the full run starts
fresh so the smoke's final shortened batch does not change the full trajectory.

## Measured results

The smoke completed 65,633 tokens with finite loss. The full run completed
8,000,156 input tokens and 244 updates. Final batch loss was 0.254834; fixed
low-SQL validation loss was 0.113348; peak allocated memory was 2.34 GiB.
History and W&B chart data were read back. [Provenance](full.json) verifies the
same initializer, optimizer settings, dataset hashes and high-ID mask as the
token-share arm. The historical local suite passed 324 tests with one skip.

| Prompt group | N | Original data + original sampler | Filter + token shares | Filter + original sampler |
| --- | ---: | ---: | ---: | ---: |
| Low | 1,343 | 944 (70.29%) | 959 (71.41%) | 939 (69.92%) |
| Medium | 973 | 563 (57.86%) | 544 (55.91%) | 550 (56.53%) |
| High | 745 | 337 (45.23%) | 329 (44.16%) | 349 (46.85%) |
| All original | 3,061 | 1,844 (60.24%) | 1,832 (59.85%) | 1,838 (60.05%) |
| Zero | 576 | 335 (58.16%) | 317 (55.03%) | 324 (56.25%) |

| Realized input-token share | Original data + original sampler | Filter + token shares | Filter + original sampler |
| --- | ---: | ---: | ---: |
| Zero SQL | 16.37% | 23.75% | 17.04% |
| Low SQL | 20.02% | 27.95% | 24.39% |
| Medium SQL | 25.93% | 27.68% | 31.62% |
| High SQL | 33.24% | 15.62% | 22.30% |
| Abstention | 4.44% | 5.00% | 4.66% |

GROUP BY references had 46.43% retention (2,421/5,214), versus 63.74%
(5,033/7,896) for other references. JOIN retention was more similar: 55.80%
versus 57.36%. These [selection diagnostics](filter-coverage.json) describe a
changed pool, not the cause of an accuracy difference.

## Explanation

The filtered/original-sampler run gained 12 high-budget matches over unfiltered B
and 20 over the token-share arm. It lost six original-panel matches overall
relative to B. Restoring the sampling algorithm improved the high result without
showing a clear aggregate benefit. All three arms use the matched newer engine
and judge; historical 61.71% mixture B accuracy is not the baseline in this table.

## Limitations

Filtering changes pool size, token exposure and shuffle trajectories even when
the sampling algorithm stays fixed. The same seed therefore does not preserve
identical question order after selection. One seed and one fixture per question
cannot establish a reliable causal effect of target correctness. A fixture match
can hide wrong queries, especially empty or all-NULL results. Existing sampled
measurements are archived in [evaluation.json](evaluation.json); the later
[weight-blend comparison](../pretrained_sft_soup/takeaways.md) reuses them.

## Next experiment

Keep the three-arm comparison as the reference. A repeated-seed comparison or a
controlled correction of selected targets would test whether the small observed
changes persist. No additional training is implied by this report.

## Sources and reproduction


- [Previous token-share experiment](../token_share/takeaways.md)
- [Original-sampler exposure reconstruction](../token_share/baseline-exposure.json)
- [Matched-engine baseline](../token_share/baseline-matched.json)
- [Shared trainer](../qwen_sft/train.py)
- [Bounded smoke](https://modal.com/apps/ansh251/main/ap-1PF5ZPvE3jshvgUDFclRjN)
- [Smoke tracking](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sql-finetuning/runs/hrmm4d71)
- [Full training and evaluation](https://modal.com/apps/ansh251/main/ap-qwmwQABu3L27dC3qLq1ULV)
- [Full training metrics](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sql-finetuning/runs/1a6224o6)
- [Verified evaluation](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sql-finetuning/runs/tahhnmdt)

Modal workspace/environment: `ansh251/main`; volume: `sqlgen-sft-data`.
Full-run directory: `sft/runs/qwen-filtered-high-original-sampler-8m-20261215-v1`.
The isolated smoke uses that name with `-smoke` appended.

```sh
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m SFT.sql_finetuning.filtered_original.run::smoke_check
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m SFT.sql_finetuning.filtered_original.run::train_and_evaluate
```
