# AdamW training smoke on the final pretrained checkpoint

Two updates completed with finite losses. This checked the training path; it did not measure SQL accuracy. Historical execution used one L4; the preserved launcher now requests A10.

## Question

Can one L4 load the raw initializer from ansh251, update it using assistant-only
SFT labels, and report held-out loss against cumulative non-padding tokens?

## Prediction

Two updates should fit in memory and produce finite losses.

## Controlled settings

| Setting | Value |
| --- | --- |
| Starting model | Final raw pretrained weights; 15 layers, width 448 |
| Historical compute | One L4; BF16 autocast |
| Updates / batch target | Two / 16,384 whole-example input tokens per update |
| Microbatch / pool | Four examples / first 64 examples per training bucket |
| Optimizer | AdamW at fixed 0.00002; weight decay 0.01 |
| Seed / gradient clipping | 42 / norm cap 1 |
| Draw probabilities | 95% SQL, 5% abstention |
| Validation | Eight fixed low-SQL examples; reference is the first post-update measurement |

## Measured results

| Update | Cumulative input tokens | Training loss | Validation loss |
| --- | ---: | ---: | ---: |
| 1 | 16,476 | 3.46661 | 3.53448 |
| 2 | 33,028 | 3.41392 | 3.45180 |

[Modal run](https://modal.com/apps/ansh251/main/ap-wc0d8ngPxcJy2P4MeohPVK) ·
[W&B run](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sql-finetuning/runs/v10l45ir)

## Explanation

Both updates completed and the second checkpoint evaluation had lower loss on
the same eight examples.

## Limitations

Two updates, one rate, and a small validation slice establish training-path
functionality. SQL execution accuracy and generated length adherence remain
unmeasured for this model.

## Next experiment

Freeze the development panel and validate checkpoint resume and generation
scoring before comparing the planned AdamW and Muon learning-rate candidates.
