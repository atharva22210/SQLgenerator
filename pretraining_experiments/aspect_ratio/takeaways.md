# 6x512 initialization and LR calibration at SQL40

## Question

Which Muon peak LR (0.005, 0.01, or 0.02) gives the lowest final raw SQL validation
loss with the proposed depth-scaled initialization, at 40% SQL document probability?

**All three runs finished. LR 0.02 was the best tested LR under the new recipe**,
with raw SQL loss 0.778605 and English loss 4.617101. This is the provisional
new-initialization reference for the shape comparison. It did **not** beat the
historical SQL40 model: that model used the old initialization at LR 0.01 and
finished at SQL 0.771386 / English 4.597765. Selecting an LR within this new
recipe and demonstrating an improvement over the old recipe are different claims.

## Prediction

Before training, we expected 0.01 to remain competitive, 0.005 to learn more
slowly, and 0.02 potentially to benefit from the new initialization or be less
stable. The results supported the slower-learning prediction for 0.005; 0.02
instead won on both corpora without numerical divergence. The hypothesis that
smaller residual output initialization limits residual growth cannot be tested
against the old initialization here because its residual RMS was not logged.

## Controlled settings

Suite **`calibration-839ddaf355d4`**, submitted 2026-12-02, ran three cases
sequentially on NVIDIA A10G GPUs. Each completed 1,000 updates and 32,768,000 input
tokens, for 98,304,000 across the suite. No GPU smoke was run, following the user's
skip-smoke instruction. No other shapes or target-size runs were launched.

| Setting | Shared value |
| --- | --- |
| Architecture | 6 layers, width 512, FFN 1408, 8 query/4 KV heads, head dimension 64 |
| Parameters | 34,479,360 total; 16,777,216 tied embedding/output; 17,702,144 other |
| Initialization | Normal std 1/sqrt(fan-in) on Q/K/V and FFN gate/up; 1/sqrt(2L fan-in) on attention output and FFN down |
| Embeddings and norms | Embedding std 0.02; norm scales start at one; output weights stay tied |
| Readout scaling | Width multiplier M=512/512=1; identity at this milestone |
| Data | SQL document probability 0.4; English 0.6; same pinned tokenizer/build |
| Training | Seed 1, context 4096, masked packing, microbatch 4, accumulation 2 |
| Optimizer | Muon hidden matrices; companion AdamW embeddings/norms, peak 0.0006 |
| QK norm / clipping | On / global gradient norm 1.0 |
| Decay | Fixed 0.1 on matrices and embedding, zero on norms |
| Schedule | WSD: 100 warmup, 700 constant, 200 linear cooldown; final LR 10% of peak |
| Evaluation | Every 200 updates; same 128 standalone documents/corpus; validation seed 12345 |
| EMA | Evaluation-only FP32 weights, half-life 1,638,400 input tokens (50 updates) |
| Precision | BF16 training compute / FP32 parameters, chunked loss size 128 |

Muon peaks were 0.005, 0.01, and 0.02; companion AdamW peak/final stayed
0.0006/0.00006 throughout. Its schedule was identical across cases. The current
Muon shape multiplier was retained once. This is not a full muP implementation.

The initial-weight SHA256 matched across all three runs:
`14b600cfb7435bd473c234b335ceaf9cd524ee48613ca71c8fba5f91c67749cb`.
Empirical matrix standard deviations were within 0.274% of their targets;
for example, the first block's attention-output std was 0.012775 (target
0.012758), FFN-down std 0.007704 (target 0.007693), and embedding std 0.019991
(target 0.02). This verifies application of the rules, not their superiority.

Corpus ID: `ff43d7752a904b649fad5b2d2dbb4df3`. Manifest SHA256:
`914bb1a0fe4adfc52f474a5f4dccea636b16242ffdc0b2cfa14a02adab54501d`.
The tokenizer fingerprint, exact configurations, initial-weight audit, diagnostic
summaries, checkpoint paths, timing, and source Volume path are preserved in
[measured_results.json](measured_results.json). See [calibration instructions](calibration.md)
and [plan.py](plan.py) for the full recipe.

## Measured results

### Final validation at update 1,000

All values are next-token cross-entropies, not SQL accuracy. Each row is one
training seed. Selection uses final raw SQL loss, with EMA observational.

| Muon peak LR | Raw SQL | Raw English | EMA SQL | EMA English | Raw SQL delta vs 0.01 | Source |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0.005 | 0.845336 | 4.727227 | 0.853052 | 4.743366 | +0.052491 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-aspect-ratio-calibration/runs/dd3b50eea80348149597633c7150727a) |
| 0.01 | 0.792845 | 4.645250 | 0.798832 | 4.658098 | 0 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-aspect-ratio-calibration/runs/0894dd750f0e46628cc5e26e81e0f0c1) |
| **0.02** | **0.778605** | **4.617101** | **0.779599** | **4.622140** | **-0.014241** | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-aspect-ratio-calibration/runs/3f1edb604a4f4b77834b6df0986b3e09) |

Against 0.01, the selected LR reduced SQL loss by 0.014241 (1.80%) and English
loss by 0.028150 (0.61%). These are relative cross-entropy changes, not accuracy
improvements or evidence of statistical significance. The highest tested LR won,
so the LR optimum has not been bracketed.

[Comparison graphs for all three cases](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-aspect-ratio-calibration/runs/bh99eimf).
All 15 scheduled evaluations, including paired EMA losses, are saved in
[validation_results.csv](validation_results.csv). At every scheduled evaluation,
raw SQL and English ranked 0.02 < 0.01 < 0.005. Both raw losses decreased between
each pair of evaluation checkpoints in every run. Mean training loss over the
last 100 updates also decreased with LR: 2.74435, 2.67818, and 2.66210 respectively.
These are comparable windows over matched training batches, not individual noisy
last-batch losses.

### End of hold versus end of cooldown

| Muon peak LR | Raw SQL at 800 | EMA SQL at 800 | Raw English at 800 | EMA English at 800 |
| --- | ---: | ---: | ---: | ---: |
| 0.005 | 0.998804 | 0.981741 | 4.976645 | 4.961740 |
| 0.01 | 0.954643 | 0.918882 | 4.900547 | 4.854124 |
| 0.02 | 0.931003 | 0.877647 | 4.878502 | 4.792975 |

EMA improved both losses at update 800 in all three cases. By update 1,000,
raw weights were better in every case. This repeats the previous experiment's
pattern: EMA may smooth the constant-LR trajectory but lag improvements during
cooldown. Only this chosen half-life and these evaluation checkpoints were tested.

### Global gradients and clipping

Norms below are accumulated loss-gradient L2 norms before clipping, not optimizer
update norms. The hold phase is updates 101–800.

| Muon peak LR | Warmup peak norm | Hold median norm | Clipped in warmup / 100 | Clipped in hold / 700 | Clipped in cooldown / 200 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.005 | 8.295 | 0.777 | 99 | 131 | 9 |
| 0.01 | 8.265 | 0.482 | 91 | 23 | 0 |
| 0.02 | 8.164 | 0.365 | 69 | 7 | 0 |

The two higher-LR runs needed no clipping during cooldown. The largest tested
LR here had fewer clipped updates: 7.6% overall versus
11.4% at 0.01 and 23.9% at 0.005. Gradients, loss, and parameter-update size are
different measurements; a larger LR need not produce larger raw loss gradients.
Attention scores and entropy were not probed in this calibration, so these
curves cannot establish an attention-saturation mechanism.

### Residual activation RMS

RMS was measured in FP32 after each block on the same fixed SQL and English
prefixes (up to 128 tokens), at initialization and every 25 updates. These are
unnormalized residual-stream outputs, not post-RMSNorm activations. Indices below
are zero-based.

All cases started with SQL RMS 0.1974 after layer 0 and 0.6165 after layer 5;
English layer-5 RMS was 0.6235. Their final observations were:

| Muon peak LR | SQL layer 0 RMS | SQL layer 5 RMS | English layer 5 RMS |
| --- | ---: | ---: | ---: |
| 0.005 | 0.5454 | 1.6973 | 2.0911 |
| 0.01 | 1.5778 | 4.6559 | 5.3013 |
| 0.02 | 3.6156 | 10.4124 | 12.6066 |

Higher LR gave substantially larger residual magnitudes, even while producing
lower global gradient norms and better validation losses within this bracket.
For 0.02, SQL layer-5 RMS was 12.9385 at update 400, 12.7647 at 800, and 10.4124
at 1,000; English was 15.3509, 14.8201, and 12.6066. These observations show
finite but substantial scale growth, not constant residual magnitude. They do
not prove that the growth is harmful or that the new initialization improved
scale control relative to the old model, which lacks matched RMS measurements.

### Actual single-update/weight RMS

Snapshots immediately before selected optimizer steps measured
`RMS(weight_after - weight_before) / RMS(weight_before)`. They include clipping,
Muon transformations, decoupled decay, and rounding. The table reports the
median across six layers at update 800 (end of hold), in percent:

| Muon peak LR | Attention output | FFN gate (expanding) | FFN down (contracting) |
| --- | ---: | ---: | ---: |
| 0.005 | 0.8143% | 0.5119% | 0.7657% |
| 0.01 | 0.9731% | 0.8698% | 0.9487% |
| 0.02 | 1.2491% | 1.2697% | 1.2810% |

Actual relative updates increased with LR; lower raw gradients did not mean
smaller weight changes. The ratios are not exactly proportional to LR because
optimizer directions and current weight norms differ. At update 1,000, median
attention-output ratios fell to 0.0807%, 0.0998%, and 0.1340%, consistent with
the scheduled cooldown. These observations do not test transfer across widths.
All 123 diagnostic observations, retaining layer identity, are in
[diagnostic_results.csv](diagnostic_results.csv).

### Data exposure and execution

Every case consumed **17,397,384 SQL** and **15,370,616 English input tokens**:
SQL supplied **53.0926%** of tokens despite its 40% document-draw probability.
Each had 32,734,323 valid next-token targets. Per-update target counts and SQL
token fractions match across the new runs and the historical SQL40 run. This
checks exposure accounting; it is not a cryptographic hash of every sampled ID.

| Muon peak LR | Training tokens/sec | Timed training seconds | Worker-call seconds | Peak reserved GPU GiB |
| --- | ---: | ---: | ---: | ---: |
| 0.005 | 58,376 | 561.33 | 735.72 | 4.336 |
| 0.01 | 55,634 | 588.99 | 738.71 | 4.336 |
| 0.02 | 54,078 | 605.93 | 806.53 | 4.336 |

Training throughput is total input tokens divided by total timed training
seconds, reconstructed from per-update rates. Timers include the occasional
pre-update parameter copies, but exclude subsequent probe evaluation, validation,
checkpoint IO, and tracking. Worker-call time includes setup and loop overhead,
but excludes container cold start and CPU-coordinator verification/publication.
Its sum was about 38.02 minutes, versus 29.27 minutes of timed training.
Neither is the complete billable duration. Actual provider dollar cost was not
retrieved. The first LR was fastest in this measurement, but sequential order
and host/runtime variation prevent attributing the difference to LR alone.

All three W&B runs report finished. Local histories have exactly 1,000 ordered
updates; LR boundaries and companion LR scaling match the plan. Each case passed
the coordinator's uploaded scalar-history, chart-table, and diagnostic-value
checks before the next case ran. Diagnostic checks include realized mixture,
companion LR, residual RMS, and update/weight ratios. Uploaded data availability
was checked, not browser rendering. Numbered checkpoints are retained at updates
100, 200, 400, 600, 800, and 1,000 in the suite directory.

## Explanation

Under the proposed new initialization and fixed decay, increasing Muon peak LR
improved both training and held-out losses across this bracket. The smaller LR
learned more slowly and kept requiring clipping more often. The selected LR's
larger relative parameter updates and larger residual activations coexisted with
lower loss gradients. These measurements establish behavior, not which of those
changes caused the quality improvement.

Fixed decay also changes cumulative shrinkage as LR changes. The product of
Muon decay factors over the schedule, ignoring all gradient updates, was 0.650427,
0.422970, and 0.178759 respectively. These are counterfactual retention factors,
not final weight-norm ratios. This calibration ranks useful fixed-lambda recipes;
it does not isolate the LR effect from the decay strength induced by that LR.
Companion AdamW's LR and decay were identical across all three cases.

The [historical SQL40 run](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-data-mixture/runs/f0e510d6a9ab47b8894722514c4e27fb)
had matching data identity, schedule, seed, architecture, QK normalization, decay,
and companion LR, but used normal std 0.02 on all matrices. At the same Muon LR
0.01, the new initialization's final SQL loss was higher by **0.021459** and
English by **0.047485**. Even after selecting new-recipe LR 0.02, losses were
higher than the old reference by **0.007219 SQL** and **0.019336 English**.
Consequently this screen does not show that the new recipe improves validation
quality at 6x512. It supplies the intended new-recipe baseline for the later
shape comparison; the old recipe remains the better observed SQL40 result.

## Limitations

- One seed per LR: no seed standard deviation or statistical-significance claim.
  A 1.80% relative loss improvement over 0.01 does not prove reproducibility.
- The highest tested LR won. This is the best tested setting, not an identified
  optimum; testing a neighboring higher LR would extend the bracket.
- LR and cumulative decay shrinkage vary together under fixed lambda 0.1.
  A constant-LR-times-decay comparison would require a separate experiment.
- Two short fixed probe documents cannot characterize all training sequences.
  Raw residual growth is not itself proof of failure; matched old-initialization
  residual measurements and wider/deeper cases are absent.
- This tests one shape and horizon. It does not establish width-wise LR transfer,
  a depth discount, muP behavior, or a winner at 138.5M parameters.
- Held-out next-token cross-entropy is not generated-SQL execution accuracy.
- The historical comparison changes a bundle of initialization rules and is
  not a same-starting-weights comparison. Non-deterministic execution also limits
  attributing small differences from a single pair to initialization alone.
- Measured runtime is not provider billing; speed differences were not repeated.

## Next experiment

Use **Muon peak 0.02** and its raw checkpoint as the provisional **new-initialization
6x512 reference**, retaining the same 40% SQL document probability, companion
AdamW 0.0006, and fixed decay 0.1 when comparing shapes. Reuse the completed
reference rather than retraining it merely to fill a comparison table. Its
checkpoint is:

`/vol/checkpoints/pretraining_experiments/aspect_ratio/calibration-839ddaf355d4/calibration-6x512-sql40-lr-0.02/latest.pt`

Before the next launch, record the exact parameter counts, predicted quality/cost
winners, and planned deep-model LR comparison from [the design](README.md).
Keep the old SQL40 result visible so a shape comparison under the new recipe
is not presented as proof that the recipe beat the old one. If choosing the
best LR itself requires more confidence, first propose a higher neighboring LR
or repeat 0.01 versus 0.02 at matched additional seeds. These are follow-up
options, not automatically submitted work.
