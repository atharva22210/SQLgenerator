# Shallow/wide SQL40 run

## Question and prediction

Can the 3×640 model match the calibrated 6×512 model's final raw SQL validation loss at 32.768M input tokens? We predicted higher throughput from fewer sequential blocks and a possible loss in SQL quality.

## Controlled settings

Both models used the same published tokenizer and corpus, seed 1, depth-scaled initialization, QK normalization, 40% SQL document sampling probability, 1,000 updates of 32,768 tokens, Muon peak 0.02, companion AdamW peak 0.0006, and decay 0.1. Both consumed 17,397,384 SQL tokens. The wide shape used 10 query heads, 5 KV heads, MLP width 1760 and a vocabulary logit multiplier of 0.8. Both retained head dimension 64 and MLP expansion 2.75. See the [plan](README.md) and [calibration measurements](measured_results.json).

## Measured results

| Model | Parameters | Raw SQL loss | Raw English loss | Training tokens/s | Peak reserved GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6×512 | 34,479,360 | 0.778605 | 4.617101 | 54,078 | 4.336 |
| 3×640 | 34,800,384 | 0.804737 | 4.676189 | 66,981 | 3.309 |

At update 200 the wide model had lower raw SQL loss (2.0611 versus 2.1062). At the end it was higher by 0.02613. Measured training throughput rose 23.9%. Throughput covers timed training steps and excludes validation, checkpointing, and tracking overhead. The two-update smoke completed first. Uploaded scalar history and chart tables passed verification for both wide runs. [Reference](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-aspect-ratio-calibration/runs/3f1edb604a4f4b77834b6df0986b3e09) · [Wide smoke](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-aspect-shapes/runs/1978d2f5b4064f9fa646a987124baa69) · [Full wide run](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-aspect-shapes/runs/e8eaef67799d42f39f739abc3fb0b648)

The final checkpoint is in the sqlgen-data volume at `/checkpoints/pretraining_experiments/aspect_ratio/shape-sql40-v1/wide-full/latest.pt`.

## Explanation and limitations

Both observations agree with the prediction. Three blocks reduce sequential work, and widening shifts more parameters into the vocabulary embedding. Either could contribute to the tradeoff. Depth, width, parameter allocation, and the readout multiplier changed together. The wide model has 0.93% more parameters. One seed and one horizon give no estimate of repeat-to-repeat variation. The validation metric measures next-token prediction.

## Next experiment

Compare the 13×384 model at the same Muon peak, then repeat that shape and seed at 0.02 × √(6/13) to test the depth discount.
