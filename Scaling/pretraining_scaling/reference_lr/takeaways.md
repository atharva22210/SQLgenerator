# Choosing the reference Muon peak

## Question and prediction

The 13×384 model had finished slightly ahead at a depth-adjusted peak of 0.01359. Its only other observation was at 0.020. A trial at 0.007 would test the lower side of that shallow minimum before a family of new shapes inherited the setting. The plan allowed one further halving if 0.007 won by more than 0.002 nats.

## Controlled settings

Each full trial started at seed 1 and consumed 32,768,000 input tokens in 1,000 updates. Warmup, stable and linear decay lasted 100, 700 and 200 updates. Matrix weight decay was 0.1, with a separate AdamW peak of 0.0006. Dimensions, depth-scaled initialization, tokenizer, masked packing, SQL40 document stream and held-out sample matched the aspect-ratio controls. The candidate was a direct Muon peak. Applying the depth factor to an already discounted candidate would have tested a different LR. [Historical shape records](../../../pretraining_experiments/aspect_ratio/deep_takeaways.md) · [Launcher](launch.py)

## Measured results

| Peak Muon LR | Raw SQL loss | Raw English loss | Source |
|---:|---:|---:|---|
| 0.0070000 | 0.787579 | 4.642574 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/175c936b65d54e728d84a925aa5dbb5e) |
| 0.0135873 | 0.771876 | 4.611870 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-aspect-shapes/runs/b7c58a73140747538a062ad2d4560f57) |
| 0.0200000 | 0.773093 | 4.611813 | [W&B](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-aspect-shapes/runs/57dafaec5e97499aa060c15b7b4fb67a) |

## Explanation

The lower-edge trial finished 0.01570 nats behind 0.01359. The experiment retained 0.02 × √(6/13) ≈ 0.0135873 as the reference and stopped. The original gap between that peak and 0.020 was only 0.00122. This supports a usable reference and a stopping decision, with little resolution between the top two settings.

## Depth transfer used for the allocation study

Let $h$ be the number of transformer layers and $\eta$ the peak Muon learning rate. The selected 13-layer control supplied the anchor for the other shapes at 32,768 input tokens per update.

$$
\eta_{13}=0.020\sqrt{6/13}\approx 0.0135873,
\qquad
\eta(h)=\eta_{13}\sqrt{13/h}.
$$

For example, $h=6$ gives a peak of 0.020. Depth transfer was a choice of training recipe. The later [LR sweep](../model_lr/takeaways.md) measured how well that choice transferred to longer runs.

## Limitations and next experiment

The control used roughly one input token per parameter. At roughly nine tokens per parameter the models take many more updates at the same batch. Whether the depth rule transfers to those longer horizons requires a fresh comparison at matched token exposure. [Longer-horizon LR results](../model_lr/takeaways.md)
