# Filtering high-thinking targets and sampling by input tokens

This combined change did not improve overall SQL accuracy in the measured run.
It made token exposure explicit, but also reduced high-thinking exposure sharply.

## Question

Does removing high-target disagreements and execution errors, while controlling
source shares by input tokens, improve on the original mixture B checkpoint?

## Prediction

Cleaner targets might help. Removing examples might reduce coverage. Neither an
accuracy gain nor a numerical effect size was assumed before the run.

## Controlled settings

| Setting | Value |
| --- | --- |
| Starting model | Same pretrained raw initializer; fresh SFT, not continuation from B |
| High-target selection | Keep 7,454 audit matches out of 13,110 high targets |
| Other targets | Existing low, medium, zero and abstention targets remain eligible |
| New sampling unit | Non-padding input tokens, including prompt and answer |
| SQL / abstention share | 95% / 5% of input tokens |
| Zero share within SQL | 25% of SQL input tokens |
| Remaining SQL share | Split across retained low/medium/high counts 13,341/13,208/7,454 |
| Training | 8M input tokens; batch target 32,768; seed 42; one A10 |
| Optimization | Muon peak 0.00424264; companion AdamW 0.000424264; hidden decay 0; eligible companion decay 0.01 |
| Schedule / clipping | 3% warmup, cosine to zero at 8M; gradient norm cap 1 |
| Response caps | SQL: zero 0, low 55, medium 79, high 512 student reasoning tokens |

Rows and token IDs are unchanged; the audit supplies a selection mask. A removed
high trace can still have an independently generated eligible zero target.
The sampler chooses the bucket furthest behind its requested token share and
consumes whole rows. Checkpoints save bucket RNGs, permutations and counters.

## Measured results

Training completed 244 updates and 8,000,025 input tokens. Final batch loss was
0.200729 and fixed eight-example low-SQL validation loss was 0.109963. These losses
are diagnostics, not SQL accuracy. The two-update smoke used 65,618 tokens;
actual history and W&B chart tables were read back, including 112 final chart tables.
A CPU reporting restart did not repeat training. Per-update history preserves
intermediate measurements, including update 100 at 3,285,611 tokens.

### Why the baseline has three historical scores

| Evaluation of the original mixture B checkpoint | Original prompts, N=3,061 | Zero prompts, N=576 |
| --- | ---: | ---: |
| Original Transformers evaluation and older judge | 1,889 (61.71%) | 343 (59.55%) |
| Same archived outputs, newer judge | 1,843 (60.21%) | 335 (58.16%) |
| Regenerated with matched vLLM settings and newer judge | 1,844 (60.24%) | 335 (58.16%) |

The newer judge compares column counts even when both result sets are empty.
Use the third row for the model comparison below; it matches the new model's
engine, BF16 precision, 1,536-token cap and judge. Native/export parity passed.

| Prompt group | N | Matched original B | Filter + token shares | Change, percentage points |
| --- | ---: | ---: | ---: | ---: |
| Low | 1,343 | 944 (70.29%) | 959 (71.41%) | +1.12 |
| Medium | 973 | 563 (57.86%) | 544 (55.91%) | -1.95 |
| High | 745 | 337 (45.23%) | 329 (44.16%) | -1.07 |
| All original | 3,061 | 1,844 (60.24%) | 1,832 (59.85%) | -0.39 |
| Zero | 576 | 335 (58.16%) | 317 (55.03%) | -3.12 |

### What the sampler changed

| Bucket | Original B realized input-token share | New target share |
| --- | ---: | ---: |
| Zero SQL | 16.3709% | 23.7500% |
| Low SQL | 20.0205% | 27.9548% |
| Medium SQL | 25.9277% | 27.6761% |
| High SQL | 33.2433% | 15.6191% |
| Abstention | 4.4376% | 5.0000% |

The [historical exposure replay](baseline-exposure.json) exactly reproduced the
original 41,575 SQL draws, 2,138 abstention draws and 10,339 zero draws, totaling
7,645,104 SQL and 355,017 abstention input tokens. The new run realized 95.0004%
SQL tokens. Input-token shares are distinct from answer-token loss weights.

### Four-sample evaluation of the new model

This separate panel contains 192 original prompts per trace budget and 576 zero
prompts: 1,152 prompts in total. Temperature is 0.8, top-p 0.95, with four samples
and the same 1,536-token cap. All attempts remain in the denominators.

| Group | N | Greedy on the same panel | Sampled pass@1 | Sampled pass@4 |
| --- | ---: | ---: | ---: | ---: |
| Low | 192 | 67.19% | 59.64% | 76.56% |
| Medium | 192 | 56.77% | 51.30% | 71.35% |
| High | 192 | 44.79% | 34.51% | 55.21% |
| Zero | 576 | 55.03% | 49.57% | 65.97% |
| All paired | 1,152 | 55.64% | 49.02% | 66.84% |

Four attempts used an average 365.19 output tokens per prompt (91.30 per attempt).
For zero prompts, four attempts used 224.36 tokens versus 58.15 for one greedy
answer. Sampled length adherence was 95.36%. No sampled evaluation of original B
is available for this comparison, so these rates do not establish a pass@4 gain.

## Explanation

The expected accuracy improvement was not observed. Low improved, but medium,
high and zero declined. High received less than half its previous token share.
That could reduce learning or coverage, but exposure alone does not explain all
changes: medium and zero also declined despite receiving more tokens.

## Limitations

This run changes both selection and sampling, so it cannot isolate either effect.
There is one seed. Matching one fixture does not prove a target is correct, and
filtering may remove useful disagreements. Pass@4 uses additional computation
and a correctness oracle; it does not measure the model's answer-selection skill.
SQL evaluation does not establish chat quality or semantic abstention quality.

## Next experiment

Hold the filtered pool fixed and restore the original example sampler. That
comparison is now recorded in [the third training arm](../filtered_original/takeaways.md).
Keep original B as a reference; this run does not support replacing it on accuracy.

## Sources and reproduction


- [High-target audit](../../../pretraining_experiments/qwen_sql_teacher/high_budget_audit/takeaways.md)
- [Previous mixture comparison](../qwen_sft/abc/takeaways.md)
- [Ansh's sampler](../../catastrophic_forgetting_mitigation/sampling.py)
- [Smoke Modal run](https://modal.com/apps/ansh251/main/ap-hHjf14mGhO9Ep7svLn89fp)
- [Smoke W&B run](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sql-finetuning/runs/3gdzfsal)
- [Full training Modal run](https://modal.com/apps/ansh251/main/ap-uNplKooHxIvf1d50queapQ)
- [Verified full-run W&B charts](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sql-finetuning/runs/7oak2jty)
- [Evaluated checkpoint and pass metrics](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sql-finetuning/runs/m6nnt5d7)
- [New-model generation](https://modal.com/apps/ansh251/main/ap-s8iylnMvAGt8MSfSOe9YCc)
- [CPU-only scoring resume and publication](https://modal.com/apps/ansh251/main/ap-9P0FeYZ23K9NcxacUOmrSI)
- [Matched-engine baseline](https://modal.com/apps/ansh251/main/ap-ASyReBjzApbbmjpRfcSiu7)
- [Historical exposure replay](https://modal.com/apps/ansh251/main/ap-GZXjh4BfdYO3bJ2ub1NCym)

```sh
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m SFT.sql_finetuning.token_share.run::smoke
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m SFT.sql_finetuning.token_share.run::full
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m SFT.sql_finetuning.token_share.run::evaluation
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m SFT.sql_finetuning.token_share.run::matched_baseline
```
