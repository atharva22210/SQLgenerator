# Muon QK normalization and weight decay

## Question and prediction

Does normalizing queries and keys improve raw held-out SQL loss at zero decay? Which decay then works best with the selected setting? We expected QK normalization could moderate growing attention scores, if present, and EMA might be more useful before cooldown. Selection used final raw SQL loss.

## Controlled settings

Suite `sweep-4d990b7e0456` used seed 1, Muon peak 0.01, companion AdamW peak 0.0006, and 32,768 tokens per update. Each model processed 32,768,000 tokens. All four used 50% SQL document-selection probability, fresh initialization,
QK normalization as specified below, and weight decay as the second variable.
The model has 6 layers, width 512, FFN 1408, 8 query / 4 KV heads, and 34,479,360
parameters with QK normalization enabled. Context was 4096 with masked packing,
microbatch 4 and accumulation 2. The WSD schedule used 100 warmup, 700 constant,
and 200 linear cooldown updates; gradient clipping was 1.0. Validation used 128
standalone documents per corpus every 200 updates with seed 12345. See the
[design](README.md) for the remaining controls and checkpoint settings.

## Measured results

| QK norm | Decay | Raw SQL | Raw English | EMA SQL | EMA English | Sources |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| False | 0 | 0.81724 | 4.84481 | 0.82203 | 4.85616 | [Training](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-muon-qk-decay-ema/runs/eeeef22b96054715a8dae3e12a90cabe) · [Attention and paired validation](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-muon-qk-decay-ema/runs/julg5a8h) |
| True | 0 | 0.77368 | 4.74400 | 0.78075 | 4.75701 | [Training](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-muon-qk-decay-ema/runs/7df0ac7693364225ad41799f7db2632e) · [Attention and paired validation](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-muon-qk-decay-ema/runs/4atgmjjw) |
| True | 0.01 | 0.77329 | 4.74277 | 0.78065 | 4.75546 | [Training](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-muon-qk-decay-ema/runs/cc4baa903ccc48f6b632608b213deddf) · [Attention and paired validation](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-muon-qk-decay-ema/runs/ud9yrua3) |
| True | 0.1 | 0.75436 | 4.71652 | 0.75878 | 4.72436 | [Training](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-muon-qk-decay-ema/runs/6f3339a8dae94c85971f23a45931b63a) · [Attention and paired validation](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-muon-qk-decay-ema/runs/0znlppkw) |

### Where the attention measurements came from

The [probe](probe.py) evaluates the same fixed SQL and English prefixes (up to
256 tokens each), at initialization and every 25 updates. For each document,
layer, and query head, it samples up to 16 query positions and includes all
causally allowed keys. There are 96 document/head combinations per observation
(2 documents × 6 layers × 8 heads), with 41 observations per run.

It computes scaled pre-softmax scores after optional QK normalization and RoPE:

`S = Q Kᵀ / sqrt(head_dim)`

For each head it saves maximum and 99th-percentile valid scores, median and
fifth-percentile normalized attention entropy, and mean token-wise Q/K L2 norms
before and after normalization. Entropy is divided by `log(allowed_key_count)`:
uniform attention is 1, and concentration on one key approaches 0. Positions
with only one allowed key are omitted.

These are probe summaries, not full training attention matrices or direct
measurements of score variance. The training run exposes `probe/max_score` and
`probe/min_p05_entropy`; the diagnostic runs linked above contain the
`attention_heads` table with update, document, layer, and head identity.
Per-head files remain at:

`/vol/checkpoints/pretraining_experiments/muon_qk_decay_ema/sweep-4d990b7e0456/<case>/probe/step-XXXXXX.json`

The analysis used those saved files plus all 1,000 training-history rows per run.
A fresh W&B API read confirmed 1,000 uploaded gradient observations for each run.
The probe token sequences match across all four cases.

### Attention-score curves

The table reports the maximum valid score across all sampled heads/documents at
each observation. The head producing that maximum can change across updates.

| QK norm | Decay | Update 100 | Update 400 | Update 800 | Update 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 0 | 6.317 | 24.145 | 21.616 | 19.694 |
| On | 0 | 7.418 | 9.510 | 11.861 | 12.083 |
| On | 0.01 | 7.523 | 9.416 | 11.807 | 12.020 |
| On | 0.1 | 7.425 | 9.684 | 11.899 | 11.950 |

QK-off began with a smaller maximum score (0.876 at initialization versus 3.823
with QK on), then developed much larger extremes. QK-on scores grew more
gradually. QK normalization therefore controlled later extremes in this probe;
it did not lower every score at every stage. Among the QK-on cases, the maximum
score trajectories are similar despite the final validation-loss differences.

### Gradient curves and clipping

`train/grad_norm` is the global L2 norm of the accumulated loss gradients across
all unique trainable parameters, measured **before clipping**. It combines the
embedding/tied output, attention projections, FFNs, and normalization parameters.
For parameters `p`, its square is `sum_p sum_i (dL/dp_i)^2`. Tied weights are
counted once. The clipping operation returns the pre-clip norm for logging;
gradients above norm 1 are scaled together to norm approximately 1, then passed
to Muon/companion AdamW.
The metric is not a single head's gradient or the optimizer's final update norm.

| QK norm | Decay | Peak global norm, updates 1–100 | Median norm, updates 101–800 | Clipped updates, 101–800 |
| --- | ---: | ---: | ---: | ---: |
| Off | 0 | 16.899 | 0.587 | 65 / 700 |
| On | 0 | 7.797 | 0.443 | 17 / 700 |
| On | 0.01 | 7.796 | 0.445 | 16 / 700 |
| On | 0.1 | 7.798 | 0.508 | 25 / 700 |

During warmup, clipping occurred on 100/100 updates with QK off and 79, 80, and
80 updates for the QK-on decay 0, 0.01, and 0.1 cases respectively. No case
needed clipping in updates 801–1,000. QK-on reduced global gradient spikes and
clipping frequency here, but the decay-0.1 quality winner did not have the
smallest gradient norm or fewest clipped updates among QK-on cases.

### Why concentration does not imply a small global gradient norm

For attention `A = softmax(S)` and output `O = A V`, the softmax derivative is
`dA_i/dS_j = A_i (delta_ij - A_j)`. A nearly one-hot row has small softmax
derivatives. This can weaken the signal for changing its attention choices.
It is a motivation for controlling score magnitudes; see the
[original attention paper](https://arxiv.org/abs/1706.03762) and
[QK normalization paper](https://arxiv.org/abs/2010.04245).

However, this derivative is only one factor in one path. For example,
`dL/dQ = (dL/dS) K / sqrt(head_dim)` also depends on the incoming gradient and
K magnitudes. The value path `dL/dV = Aᵀ (dL/dO)` does not traverse the softmax
derivative. FFNs, output projections, embeddings, and residual connections also
carry gradients. Consequently a few concentrated heads can coexist with large
global parameter gradients, as observed here.

The largest global spikes were during warmup. We did not measure individual Q/K/V
gradient norms, score gradients, or softmax Jacobians. The data therefore do not
prove local vanishing gradients, identify which parameters caused the global
spikes, or establish saturation as the cause of the validation gap.

### EMA: what was averaged and when it helped

EMA is an exponential moving average of model weights, separate from optimizer
momentum. A shadow model starts as a copy of the initial weights. After every
optimizer step, each unique parameter is averaged in FP32:

`EMA_new = beta * EMA_old + (1 - beta) * raw_after_step`

We used `beta = 2^(-tokens_this_update / 1,638,400)`. At 32,768 input tokens per
update this is `2^(-1/50)`, approximately **0.98623**: 98.623% old EMA plus 1.377%
current raw weights. The half-life is 50 updates: an older EMA state's
contribution halves over that interval. It is not a sliding average limited to
the last 50 snapshots. Tied weights are averaged once. The shadow is evaluation
only, is saved with checkpoints, and never supplies training forwards or updates.
Raw and EMA validation use identical documents.

| QK norm | Decay | Raw SQL at 800 | EMA SQL at 800 | Raw English at 800 | EMA English at 800 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 0 | 0.95168 | 0.91367 | 5.08332 | 5.02977 |
| On | 0 | 0.90231 | 0.88747 | 4.97898 | 4.95302 |
| On | 0.01 | 0.90404 | 0.88780 | 4.98384 | 4.95438 |
| On | 0.1 | 0.89248 | 0.85949 | 4.96714 | 4.91053 |

At the end of the constant-LR phase (800), EMA improved both validation losses
in all four cases. After cooldown (1,000), raw weights were better on both
corpora in all four cases, as shown in the final-results table. This is
consistent with averaging smoothing a fluctuating trajectory during the hold,
then lagging improvements during cooldown. It supports raw weights for final
selection at this horizon, not rejecting EMA at every checkpoint or half-life.

## Explanation

The QK-off versus QK-on comparison at zero decay isolates the architecture
change: QK-on lowered final losses, moderated later probe-score extremes, and reduced global clipping. These
observations are consistent with better control of attention concentration;
they do not establish the mechanism causing the quality improvement.

With QK enabled, decay 0.01 produced nearly the same final losses as zero, while
0.1 had the lowest final SQL and English losses tested. The strong-decay case's
attention maxima were similar to other QK-on cases, and its global gradients
were not the smallest. Its additional benefit cannot be explained merely as
having the smallest scores or gradients. Lower underlying pre-normalization Q/K
norms with stronger decay are compatible with its action on weights, but the
study does not isolate regularization from optimization effects.

## Limitations

- One seed and one 32.768M-token horizon; no repeated-seed standard deviation or
  significance claim is available.
- Two short fixed probe documents, sampled query positions, and probe maxima
  cannot characterize all 4096-token training examples or the whole corpus.
- Concentrated attention can be useful, and the probe did not directly measure
  gradient suppression.
- Global gradient norms cannot locate a problematic layer/head or distinguish
  Q/K gradients from V, FFN, embedding, and normalization contributions.
- QK normalization at nonzero decay was not compared with QK-off at the same
  decay, leaving that interaction unmeasured.
- EMA conclusions apply to the one chosen half-life and evaluation checkpoints.
- Validation loss is not SQL execution accuracy. Correlated changes in attention,
  clipping, and loss do not by themselves demonstrate causation.

## Next experiment

The original follow-up was to hold QK on and decay at 0.1 during a SQL–English
mixture comparison and track realized token exposure and both validation losses.
That comparison is now [completed](../data_mixture/takeaways.md). The user defined
its 25%, 40%, and 50% settings as **document-choice probabilities**, superseding
the original proposal to target token shares. Retain measured token shares
alongside those settings so their meaning remains explicit.

For a targeted mechanism study, log Q/K/V gradient norms and score gradients
for preselected heads alongside scores and entropy, using the same examples.
This would test whether concentrated QK-off heads receive reduced
attention-routing gradients. It is a proposed experiment, not a measured result
or an automatically launched run. The planned depth/width comparison can use
the selected QK/decay settings without assuming this mechanism has been proved.
