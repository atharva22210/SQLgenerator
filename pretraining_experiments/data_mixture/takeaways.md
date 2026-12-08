# SQL document mixture comparison

## Question

With the Muon/QK/decay winner fixed, how do SQL document-choice probabilities
25%, 40%, and 50% affect held-out SQL and English next-token loss at a fixed
training budget?

**The predicted tradeoff appeared:** 25% produced the lowest English loss,
while 50% produced the lowest SQL loss. The 40% case traded a smaller SQL loss
increase for an English improvement. Under the prespecified final raw SQL loss
criterion, **50% is the provisional winner**; no case wins on both corpora.

## Prediction

Before training, we expected more English exposure to lower English loss at
some cost to SQL loss, with 40% a possible compromise. These predictions were
qualitative; no numeric loss forecast or acceptable SQL-loss penalty was set.
Document probabilities were the experimental variable. Realized token shares
were measured outcomes, not quotas.

## Controlled settings

Suite **`sweep-e8543a457099`** ran all three cases sequentially on an NVIDIA A10G.
Each started fresh at seed 1 and completed 1,000 updates, processing exactly
32,768,000 input tokens (98,304,000 across the suite). No smoke run was performed,
as requested. The 50% case is the within-suite reference.

All cases used the same 34,479,360-parameter model: 6 layers, width 512, FFN 1408,
8 query / 4 KV heads, QK normalization on, and a 32,768-token vocabulary. The tied
embedding/output matrix accounts for 16,777,216 parameters; other parameters
account for 17,702,144. Initialization std was 0.02.

Context was 4096 with masked document packing, microbatch 4 and accumulation 2
(32,768 input tokens/update). Muon peak/final LR was 0.01/0.001; companion AdamW
peak/final LR was 0.0006/0.00006. Decay was 0.1 on hidden matrices and embedding,
zero on normalization vectors. Global gradient clipping was 1.0. WSD used 100
warmup, 700 constant, and 200 linear cooldown updates. BF16 compute, FP32
parameters, and chunked loss with chunk size 128 were shared.

Validation used the same 128 standalone documents per corpus every 200 updates,
with validation seed 12345. EMA was observational, with a 1,638,400-input-token
half-life (50 updates). Selection uses raw weights. Dataset identity and all
configuration fields match across cases apart from `sql_fraction`.

The pinned SQL corpus ID was `ff43d7752a904b649fad5b2d2dbb4df3`; manifest SHA256
was `914bb1a0fe4adfc52f474a5f4dccea636b16242ffdc0b2cfa14a02adab54501d`.
The tokenizer fingerprint, complete settings, measured summaries, and source
Volume path are preserved in [measured_results.json](measured_results.json).
See also the [design](README.md) and [configuration](plan.py).

## Measured results

### Final validation at update 1,000

Losses below are next-token cross-entropy; lower is better. Deltas subtract the
50% reference. Every cell is one observation at training seed 1, not a seed mean.

| SQL document probability | Raw SQL loss | SQL delta vs 50% | Raw English loss | English delta vs 50% | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| 25% | 0.812242 | +0.056965 | **4.434630** | -0.278259 | [W&B run](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-data-mixture/runs/df4700263d184078ae9861f1f4a8c81d) |
| 40% | 0.771386 | +0.016109 | 4.597765 | -0.115124 | [W&B run](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-data-mixture/runs/f0e510d6a9ab47b8894722514c4e27fb) |
| 50% | **0.755277** | 0 | 4.712889 | 0 | [W&B run](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-data-mixture/runs/8dfbcd3195794fd895cac403dc8e7c94) |

Relative to 50%, 25% lowered English cross-entropy by 5.90% while raising SQL
cross-entropy by 7.54%. At 40%, the corresponding changes were -2.44% and +2.13%.
These percentages describe loss changes, not accuracy changes. Choosing the
compromise requires an explicit preference between SQL and English quality.

### Hold-end and EMA observations

| SQL document probability | Raw SQL at 800 | Raw English at 800 | Final EMA SQL | Final EMA English |
| --- | ---: | ---: | ---: | ---: |
| 25% | 0.962307 | 4.670537 | 0.815621 | 4.442030 |
| 40% | 0.912914 | 4.845795 | 0.774538 | 4.607412 |
| 50% | 0.890492 | 4.965943 | 0.758730 | 4.721479 |

Both raw losses fell between update 800 and 1,000 for every mixture, preserving
the final tradeoff. EMA finished slightly above raw loss on both corpora in all
three cases. This supports using raw weights for this comparison; it does not
show that other EMA half-lives or training horizons would behave the same way.

The [full validation observations](validation_results.csv) preserve all five
scheduled evaluations and their raw/EMA losses. English ranked 25% < 40% < 50%
at every evaluation. SQL ranked 50% < 40% < 25% except at update 600, where 40%
was slightly below 50% (1.072510 versus 1.078771). The final ordering should not
be described as holding at every intermediate checkpoint.

### Realized data exposure

| SQL document probability | SQL input tokens | English input tokens | Realized SQL token share | Valid prediction targets |
| --- | ---: | ---: | ---: | ---: |
| 25% | 11,925,980 | 20,842,020 | 36.3952% | 32,731,522 |
| 40% | 17,397,384 | 15,370,616 | 53.0926% | 32,734,323 |
| 50% | 20,589,610 | 12,178,390 | 62.8345% | 32,736,263 |

Shares are token-weighted over all 1,000 updates. SQL contributed more tokens
than its document probability in every case, consistent with longer sampled SQL
prefixes. At 40% SQL document probability, SQL still occupied more than half the
input tokens. The 25% case was the only English-majority token mixture tested.
Masking document boundaries produces slightly different valid-target totals;
input-token budgets are exactly equal.

### Throughput, memory, and logging checks

| SQL document probability | Training tokens/sec | Timed training seconds | Peak reserved GPU GiB | Clipped updates / 1,000 | Clipped after warmup / 900 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25% | 55,810 | 587.13 | 4.336 | 90 | 21 |
| 40% | 58,108 | 563.91 | 4.336 | 105 | 29 |
| 50% | 58,238 | 562.65 | 4.336 | 109 | 28 |

Aggregate training throughput is total input tokens divided by the sum of
per-update training durations, reconstructed as `32768 / effective_tokens_per_sec`.
It is not an arithmetic mean of rates. Training timers exclude validation,
checkpoint IO, W&B, and startup. These are **not end-to-end durations or billed
costs**; actual provider cost was not retrieved. The sequential execution order
also confounds mixture with runtime variation, so the small speed differences
cannot establish a reproducible cost winner.

All three saved results contain 1,000 update rows and the expected five validation
points. LR boundaries match the plan: 0.0001 at update 1, 0.01 at 100 and 800,
0.009955 at 801, and 0.001 at 1,000. The coordinator recorded successful W&B
scalar-history and chart-table verification for all cases; its mixture-history
check also passed before continuing. This establishes uploaded data availability,
not browser rendering. Each run retains settings, metrics, results, and numbered
checkpoints in the Volume directory named in the measurement snapshot.

## Explanation

The observations agree with the exposure prediction: increasing English training
tokens coincided with lower English validation loss and higher final SQL loss.
At a fixed total budget, reducing SQL probability directly reallocates exposure
to English. This is a plausible explanation for the tradeoff; these runs do not
isolate whether the effect comes from distinct document diversity, repetitions,
or other corpus properties.

The 40% case offers a smaller tradeoff than 25%: against 50%, it reduces English
loss by 0.115124 while increasing SQL loss by 0.016109. Neither corpus's numerical
loss scale defines how much that tradeoff is worth for downstream SQL generation.
Under the existing SQL-first rule, retain **50% document probability** as the
provisional baseline for the depth/width experiment. Switching to 40% would be a
new quality tradeoff decision, rather than the measured SQL-loss winner.

The new 50% reference is close to the prior QK-on/decay-0.1 result: raw SQL
0.755277 versus 0.75436, English 4.712889 versus 4.71652. The settings agree, but
this small discrepancy is not a repeated-seed variance estimate or proof of
bitwise reproducibility. The original settings and source links remain in the
[Muon follow-up takeaways](../muon_qk_decay_ema/takeaways.md). Use the new 50% run
for within-suite deltas rather than substituting historical values.

## Limitations

- One training seed per mixture; no sample standard deviation or statistical
  significance estimate is available. Validation batches are not independent
  training seeds.
- Conclusions apply to this model, tokenizer, fixed validation sample, and
  32.768M-token horizon. A larger model or longer run could change the tradeoff.
- These are next-token losses, not generated-SQL validity or execution accuracy.
  Lower English loss alone does not establish better SQL reasoning.
- Configured probabilities control document draws, not exact document counts or
  token quotas. Actual data streams differ across mixtures despite shared seeds.
- Input budgets match, but valid-target counts differ slightly. No numeric
  acceptable SQL-loss penalty was specified for selecting a compromise.
- Runtime measurements exclude overhead and dollar billing. The single sequential
  measurement per mixture cannot establish a reliable speed/cost ranking.

## Next experiment

For the planned depth/width comparison, fix the mixture at the provisional
SQL-loss winner, **50% SQL document probability**, and keep tokenizer, dataset,
context, and token budget shared. Predict quality and throughput winners before
running, count embeddings separately, and give a close loser one neighboring LR
before attributing the gap to architecture. Do not change mixture and shape in
the same comparison.

If the English improvement motivates adopting 40%, first state the acceptable
SQL-quality tradeoff and compare 40% with 50% at additional matched seeds and/or
on held-out SQL generation. Report each seed, mean, sample standard deviation,
and seed count if repeated. This is proposed follow-up work, not a measured
result or an automatically launched experiment.
