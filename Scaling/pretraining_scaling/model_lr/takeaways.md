# Learning rate and batch size at matched token exposure

## Question and prediction

The compute study gave each shape a depth-adjusted Muon peak. Could a shape do better at the same token budget by changing the peak? Would a larger or smaller batch improve the winning recipe? The starting prediction was a decreasing LR with model size and a potentially broad range of usable rates. Before the middle-model batch trials, the prediction favored 32K, with 16K potentially close and 64K third.

## Controlled settings

The original winners supplied three completed 32K controls. Every new trial began from the same seed and used the corresponding shape, SQL40 data, 20-update reference warmup at 32K, 15% WSD cooldown and the same final evaluation. Peak and final Muon rates changed together, with the final rate one tenth of peak. The companion AdamW peak stayed at 0.0006. Changing peak LR also changes cumulative decoupled weight shrinkage at fixed decay coefficient. New trials had independent checkpoint directories; recovery resumed from saved optimizer and RNG state. [Outer-model launcher](launch.py) · [Middle-model launcher](middle.py) · [Lower-edge trials](lower_peak.py) · [Large-model batch comparison](large_batch.py)

## Measured results

The first four trials tested half and double the existing rates at the extremes of model size. At 4×128 the half rate gained only 0.00182 nats. At 9×256 it gained 0.02427. This shifted the middle model's search downward. Its existing 0.020 control and two new trials at 0.005 and 0.010 bracketed the winner without another high-rate run. One additional quarter-rate trial at each outer size then tested its lower edge. Each table row links to the corresponding endpoint; comparisons reuse the three existing controls.

| Shape | Batch | Muon peak | Updates | Raw SQL loss | Raw English loss | Source |
|---|---:|---:|---:|---:|---:|---|
| 4×128 | 32,768 | 0.006124 | 1,424 | 0.886733 | 4.908918 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/396677a662d34e4b9ee9a266a9166862) |
| 4×128 | 32,768 | 0.012247 | 1,424 | 0.890718 | 4.910728 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/ece54258f85e4aaf81111552e34d6346) |
| 4×128 | 32,768 | 0.024495 | 1,424 | 0.892536 | 4.897071 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/b37d1053d1924192bbd13f6ae48d9d60) |
| 4×128 | 32,768 | 0.048990 | 1,424 | 0.912909 | 4.941813 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/16f87c262a6841168a4d2638a5fb133f) |
| 6×192 | 16,384 | 0.007071 | 4,800 | 0.740078 | 4.548931 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/4819eb8c38924938b234011ed5f12ef0) |
| 6×192 | 32,768 | 0.005000 | 2,400 | 0.720743 | 4.487948 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/c0c2bcd55ddc4e0391fd47fb66e04516) |
| 6×192 | 32,768 | 0.010000 | 2,400 | 0.717707 | 4.485775 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/d2fc9b1b42be4ec0885dfcc4a8eb7924) |
| 6×192 | 32,768 | 0.020000 | 2,400 | 0.727099 | 4.491459 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/0d6f5c9261e74605b1a2bf1880eb1bbf) |
| 6×192 | 65,536 | 0.014142 | 1,200 | 0.749426 | 4.541921 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/f1bb4c8ccf204fb29e919070b923b250) |
| 9×256 | 16,384 | 0.005774 | 8,518 | 0.610864 | 4.228379 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/47a8916f168a4e6bb96d9cbbc5dc7d41) |
| 9×256 | 32,768 | 0.004082 | 4,259 | 0.600550 | 4.145205 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/34426635999749308b1fc07cd064fb3e) |
| 9×256 | 32,768 | 0.008165 | 4,259 | 0.584218 | 4.122125 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/4156fbb35d814b5d9fc91aa5d485ae74) |
| 9×256 | 32,768 | 0.016330 | 4,259 | 0.608489 | 4.176909 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/a48d37fc0f9b42e6a3974d18598c10a7) |
| 9×256 | 32,768 | 0.032660 | 4,259 | 0.641323 | 4.252484 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/5025eab4d49042b693c29b5ed6f6c301) |
| 9×256 | 65,536 | 0.011547 | 2,130 | 0.589869 | 4.125998 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/5f5e781b704a4d4cb6445f264de7c3f0) |

![Excess final SQL loss at tested Muon peaks and effective batches; shaded region is the practical tie tolerance](../figures/lr_and_batch.png)

Within each shape the plot subtracts that shape’s best 32K SQL loss. Points are individual observations; the shaded band spans the 0.002 decision margin.

## Explanation

**The LR search resolved two interior peaks and one open edge.** At 4×128 the quarter rate beat the half rate by 0.00399. Another lower LR could still win. At 6×192, 0.010 beat 0.005 by 0.00304. At 9×256, lowering the rate from 0.00816 to 0.00408 worsened loss by 0.01633. The winning peaks rise, then fall with parameter count. The descriptive exponent of +0.265 is weak evidence for increasing LR at larger sizes. One possible reason the depth rule needed adjustment is that the original control trained for 1,000 updates, whereas the larger tuned model trained for 4,259. The study varies depth, width and horizon together.

**32K won both batch comparisons.** Halving or doubling batch changes update count and the noise in each update. The chosen LR adjustment was the selected peak at 32K times √(new batch/32K). For 6×192 the loss penalties at 16K and 64K were 0.02237 and 0.03172; the predicted close tie with 16K did not materialize. For 9×256, 64K beat 16K but trailed 32K by 0.00565. Warmup and cooldown boundaries were matched in tokens to rounding. For the larger model, 4,259 updates at 32K required rounding to 2,130 at 64K, or 32,768 additional training tokens (0.024%).

**English and SQL can favor different changes.** At C1 the tuned SQL winner raised English loss from 4.89707 to 4.90892. At C2 and C3 both losses improved. Reporting both metrics preserves that tradeoff when choosing a future SFT initialization.

## Learning rate at a chosen size and batch

Let $N$ be total trainable parameters and $B$ be input tokens per optimizer update. For training near nine tokens per parameter, the descriptive fit to the three best tested Muon peaks at $B=32{,}768$ is

$$
\eta_{32K}(N)\approx 0.00802\left(\frac{N}{9\times10^6}\right)^{0.265}.
$$

At 50M parameters this gives a peak of about 0.0126. This estimate already incorporates the observed rates at different depths. Applying depth transfer again would count that adjustment twice. The small model’s open lower edge and the nonmonotonic winners make this exponent especially uncertain.

For the outer-batch trials we used each shape’s **measured** winning 32K peak and chose the new peak with

$$
\eta(B)=\eta_{32K}\sqrt{\frac{B}{32{,}768}}.
$$

For 9×256, $\eta_{32K}=0.008165$ gives 0.005774 at 16K and 0.011547 at 64K. The square-root factor was the trial design. The measured batch recommendation is $B=32{,}768$ for the two tested shapes; these observations leave the exponent of a batch-versus-size power law unresolved. Both equations concern Muon. The companion AdamW peak stayed at 0.0006.

## Limitations and next experiment

The batch trials compare one LR per outer batch. More tuning might change the ranking, and a single seed leaves seed variation unmeasured. The study stopped after two architectures favored 32K; no 4×128 batch sweep was needed for that decision. For a prospective 50M run, carry 32K forward and test whether the transferred peak remains stable. Record the chosen recipe before seeing its loss. [50M prediction and downstream evaluation](../README.md#a-prospective-50m-run)
