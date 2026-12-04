# How much model, how much data? Scaling a small SQL language model

A larger transformer can learn more from each token, but it also costs more to train on that token. With a fixed compute allowance, spending more on model size leaves less for examples. This study trained a family of small SQL language models on three compute budgets, then tuned the optimizer on the best measured allocation at each budget. The practical question was how to spend the next training dollar on a model approaching 50 million parameters.

**The best configurations we trained used about nine input tokens per total trainable parameter.** At the middle budget, the first sweep suggested only three. One additional model between the original sizes changed that conclusion. The learning-rate study produced a different kind of result: useful settings for three models, but little evidence for a reliable learning-rate exponent. A batch of 32,768 tokens won both direct batch comparisons.

| Compute allowance | Best tested model (layers × width) | Parameters | Input tokens | Tokens per parameter | SQL loss, shared recipe | SQL loss, tuned LR |
|---|---|---:|---:|---:|---:|---:|
| C1 · 2 × 10¹⁵ FLOPs | 4×128 | 4.93M | 46.66M | 9.46 | 0.89254 | 0.88673 |
| C2 · 6 × 10¹⁵ FLOPs | 6×192 | 8.78M | 78.64M | 8.95 | 0.72710 | 0.71771 |
| C3 · 1.8 × 10¹⁶ FLOPs | 9×256 | 15.03M | 139.56M | 9.29 | 0.60849 | 0.58422 |

Each loss is raw held-out next-token cross-entropy in nats per predicted target; lower is better. Shape comparisons used the same LR transfer rule. The final column gives each selected model the benefit of its own LR trials. All results use one training seed. A difference of 0.002 nats was the predeclared practical tie margin for spending decisions. [Measurements and individual W&B runs](measurements.csv) · [Interactive W&B allocation panels](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/alloc-v1-0.013587324409735148)

## Establishing a reference rate

An earlier shape comparison had favored a 13-layer, 384-wide model at about 34M parameters and 32.768M input tokens. It supplied two matched controls. Peak Muon LR 0.01359 gave SQL loss 0.77188, fractionally better than 0.77309 at 0.020. Before transferring a rate to other depths, a trial at 0.007 tested whether the lower edge was still improving. Loss rose to 0.78758. The study kept 0.01359 as its reference and applied a peak of 0.01359 × √(13/layers) to each new architecture. This established a common **recipe** for comparing sizes. Its performance at longer training horizons remained an experimental question. [Calibration takeaway](reference_lr/takeaways.md)

## Buying an equal amount of compute

Model size **N** counts the tied vocabulary matrix once. Training tokens **D** count inputs seen, including repeat exposure. The objective was to vary N and D while holding estimated training compute **C** fixed. The usual approximation C ≈ 6ND provided a first draft of the grid. At these sizes, the output projection to 32,768 vocabulary scores is a substantial fraction of the work, especially at width 128. The launch grid used a shape-specific estimate instead.

1. Count the multiply-adds in the attention projections, SwiGLU projections and vocabulary head from their dimensions. Chunked loss scores 128 positions at a time to save memory; each position still receives the full vocabulary. Checkpointing also recomputes the vocabulary projection during backward.
2. Sample 16 packed microbatches on CPU. Two documents in one packed row attend within their own boundaries, so document lengths determine the number of causal attention pairs. The sample covered 262,144 input tokens.
3. Divide estimated operations by sampled input tokens to get FLOPs per token. Divide C by that number, then round to whole optimizer updates. For 6×192 at C2, this bought 2,400 updates of 32,768 tokens, or 78,643,200 inputs. A GPU smoke run measured memory and speed and checked actual metric uploads. GPU seconds determine cost; operation counts define the equal-compute comparison. [Budget calculation](compute_allocation/budgets.py)

The shared recipe used BF16, a 4,096-token context, masked document packing, a 40% probability of sampling a SQL document, QK normalization, depth-scaled initialization, width-scaled logits, Muon on hidden matrices and companion AdamW peak 0.0006. Document sampling probability and realized SQL token fraction can differ because document lengths vary. Holding the effective batch at 32,768 throughout the allocation study made changes in the number of updates traceable to the token budget. Each endpoint used the same validation seed and 128 batches per corpus. [Reference training recipe](../../pretraining_experiments/aspect_ratio/plan.py) · [Shape construction](recipe.py)

### How one training path supplied several endpoints

Warmup–stable–decay (WSD) lets a short run and a longer run share their early updates. Each shape warmed up for 20 updates, then stayed at peak LR. For an endpoint of U updates, the trainer saved a stable checkpoint at U − round(0.15U), then decayed a copy linearly to one tenth of peak. The optimizer moments, RNG state, and cumulative token count travel with the weights. Continuing the stable copy preserves the high LR appropriate to the longer horizon.

```mermaid
flowchart LR
    W["Warm up once"] --> S["Stable LR"]
    S --> F1["Save first fork"]
    F1 --> D1["Decay for final 15%"] --> C1["Evaluate short endpoint"]
    F1 --> F2["Continue at stable LR to next fork"]
    F2 --> D2["Decay for final 15%"] --> C2["Evaluate longer endpoint"]
```

The 4×128 C3 follow-up illustrates the saving. C2 ended at update 4,271; its reusable stable fork was update 3,630. C3 ended at 12,812. The extension required **9,182 additional updates**, because the C2 cooldown followed its own path. [Branching and verification](compute_allocation/launch.py)

## How a missing model changed the apparent scaling rule

The nine scheduled endpoints gave three model sizes at each budget. The smallest scheduled model won at C1, the middle model won at C2, and the smallest scheduled model again won at C3. Three follow-ups answered different questions:

- **C1, 3×128:** going smaller than 4×128 raised SQL loss from 0.89254 to 0.91501. This bracketed the C1 winner.
- **C3, 4×128:** spending almost 420M tokens on the small model brought its loss down to 0.71937. The 9×256 model still won at 0.60849 with about a third as many tokens. This bracketed the C3 winner.
- **C2, 6×192:** the original ladder jumped from 4.93M to 15.03M parameters. A local quadratic predicted a minimum near 9.29M. At 8.78M parameters, 6×192 beat the previous winner by 0.01012 nats. Its four query heads and two KV heads preserve the grouping rule at width 192, with head dimension 48 in place of the family's usual 64.

![Measured SQL loss against model size and token exposure, and English loss against model size, at each compute allowance](figures/endpoints.png)

The two SQL panels reproduce the coordinates exported from the W&B scatter tables. The English panel uses the corresponding verified run summaries. Each dot is one completed endpoint. Read one color across the first two panels to compare purchases at a fixed compute budget. The lowest SQL and English losses occurred at the same three allocations. The original English minima were 4.897, 4.491 and 4.177. English cross-entropy measures general next-token prediction; downstream MySQL execution requires a separate evaluation. [Open the source W&B panels](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/alloc-v1-0.013587324409735148) · [Endpoint table, interpolation and prediction errors](compute_allocation/takeaways.md)

## Scaling curves and what the dots support

![Measured winning parameter counts, input-token budgets and SQL losses with fitted power laws over the tested compute range](figures/scaling_fits.png)

Dots mark the measured winners. Dashed lines are least-squares fits in log–log space over the measured range. In the loss panel, the second series uses the best LR observed for each winning shape. Neighboring shapes received fewer tuning trials. This helps explain why the best-loss curve steepened after tuning even though the winning sizes remained the same.

Let **c = C / (2 × 10¹⁵ FLOPs)**, so the three measured budgets have c = 1, 3 and 9.

| Quantity | Local fit | Interpretation |
|---|---|---|
| Winning parameter count | N ≈ 4.966M × c⁰·⁵⁰⁷ | Tripling compute bought about 1.7× as many parameters. |
| Winning token budget | D ≈ 46.262M × c⁰·⁴⁹⁹ | The same tripling bought about 1.7× as many tokens. |
| Lowest observed SQL loss | 0.889 × c⁻⁰·¹⁷⁴ original; 0.886 × c⁻⁰·¹⁹⁰ after LR tuning | These are two different levels of tuning on this dataset. |
| English loss at the original winners | ≈ 4.89 × c⁻⁰·⁰⁷² | A descriptive trend for the English validation distribution. |

The ratio N/D at the measured winners was 0.106, 0.112 and 0.108. The continuous optimum is less certain. Local parabolas place it between the tested sizes and imply roughly **5–7 tokens per parameter**, compared with about **9** at the actual winners. At equally spaced log budgets the end budgets determine the fitted slope; the C2 follow-up tested whether an intermediate observation followed that trend. A separate fit to all 12 losses estimates L(N,D) for individual allocations, including poor ones. Its held-out errors are large enough to change a proposed architecture decision. [Fits and sensitivity checks](compute_allocation/takeaways.md)

## Tuning the three winning allocations

The allocation experiment had treated depth-based LR transfer as a control. Testing it showed why the recipe deserved its own comparison. At 32K batch, 9×256 improved from 0.60849 to 0.58422 when its rate was halved. The middle model also preferred half its original rate; the smallest model kept improving down to the lowest tested rate. A longer training horizon could favor smaller steps. The shapes and their update counts changed together, so these runs leave that explanation open.

| Shape | Best tested Muon peak at 32K | SQL loss | Evidence around the peak |
|---|---:|---:|---|
| 4×128 | 0.00612 | 0.88673 | Lower edge still open |
| 6×192 | 0.01000 | 0.71771 | Worse observed rates on both sides |
| 9×256 | 0.00816 | 0.58422 | Worse observed rates on both sides |

Changing batch size changes the number of optimizer updates for the same tokens. Each outer batch therefore got a candidate peak of **η₃₂ₖ × √(batch/32,768)**. At 6×192, 16K meant 4,800 updates and 64K meant 1,200, compared with 2,400 at 32K. Both alternatives lost. The larger model repeated the comparison and also favored 32K. These results support using 32K as the default; with one LR tried at each outer batch and two architectures tested, a batch-size exponent would have little empirical basis. [LR and batch takeaway](model_lr/takeaways.md)

## A prospective 50M run

For a model near **50M total parameters**, the allocation fit suggests **448–450M input tokens**, about **1.9 × 10¹⁷ training FLOPs** and roughly **13,733 updates at 32K batch**. Choose valid layer and head counts first, then audit that shape's FLOPs per token to set its final horizon. A descriptive fit to the three LR winners gives η₃₂ₖ ≈ 0.00802 × (N/9M)⁰·²⁶⁵, or **0.0126** at 50M. This is already a peak for the proposed model; applying the depth adjustment again would change the prediction. The observed LRs rise and then fall, which makes this the least certain optimizer setting in the recipe.

Record SQL predictions of **0.40** under the original curve and **0.37** under the selectively tuned curve, and English loss of about **3.5**, before training. This would be about **10.6× the largest measured compute allowance**. The projected losses are hypotheses. A subsequent matched SFT comparison on the 50M and 9×256 checkpoints, judged on unseen schemas and populated MySQL fixtures, would measure what the extra pretraining bought for text-to-SQL. [Earlier SFT pilot and fixture limitations](../../pretraining_experiments/mysql_sft_pilot/takeaways.md)

## Reproducing the study

Use the repository's locked Python environment. Training used Modal A10 workers, the pinned SQL40 dataset and W&B verification of uploaded scalar history and chart rows. The CPU audit below reads the corpus and prints the grid. Supplying a shape submits a paid endpoint. The source revision for the historical shape controls is linked in the calibration takeaway.

```sh
uv run modal run -m Scaling.pretraining_scaling.compute_allocation.launch --reference-lr 0.013587324409735148
uv run python -m Scaling.pretraining_scaling.compute_allocation.compare path/to/first/verified.json path/to/second/verified.json path/to/third/verified.json
uv run --no-project --with matplotlib python Scaling/pretraining_scaling/figures/plot_scaling.py
```

The figures rebuild locally from the [measurement table](measurements.csv) without a GPU or W&B account. The table includes run URLs, token exposure, batch, peaks and both corpus losses. The [original plan](study_plan.md) preserves the initial grid, spending gates and smoke commands. The [detached coordinator](submit_study.py) covers the original sequence; the subsequent edge, midpoint and optimizer trials are documented in their respective takeaways.
