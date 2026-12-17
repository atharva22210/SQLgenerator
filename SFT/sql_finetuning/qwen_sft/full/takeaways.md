# Training our model on Qwen reasoning answers

The 8M-token run learned to predict the saved responses more accurately. Its
loss alone did not establish that generated SQL was correct.

## Question

Can our pretrained 48.6M model learn SQL, reasoning format and schema-based
abstention from the refreshed Qwen-written targets?

## Prediction

We expected loss to fall on a fixed held-out SQL slice. The sampler targeted
95% SQL by example. No numerical SQL-accuracy prediction was recorded.

## Controlled settings

| Setting | Value |
| --- | --- |
| Trainable model | Our pretrained 15-layer, width-448 model; Qwen is the data generator |
| Training data | Qwen reasoning SQL targets plus existing schema-based abstention targets |
| Direct-answer SQL targets | Not included in this run |
| Sampling | 95% SQL / 5% abstention by example |
| Input-token budget / batch target | 8M / 32,768 non-padding tokens |
| Optimizer | Muon peak 0.00424264; companion AdamW peak 0.000424264 |
| Weight decay | Hidden matrices 0; eligible companion parameters 0.01 |
| Schedule / seed / GPU | 3% warmup, then cosine decay; 42; one A10 |
| Loss check | Eight fixed low-budget validation examples |

The SQL release was `qwen-coder7b-full-c200/tokenized`, under
`sft/sft-prep-20261206-v1` on `ansh251/main/sqlgen-sft-data`.
This fixed-recipe run is separate from the [earlier optimizer search](../../initial_sft/search_takeaways.md).

## Measured results

| Measurement | Result |
| --- | ---: |
| Completed input tokens | 8,000,105 |
| Optimizer updates | 244 |
| SQL examples / input tokens | 37,853 / 7,672,187 |
| Abstention examples / input tokens | 1,971 / 327,918 |
| Fixed low-SQL validation loss, first update → final | 2.321 → 0.113 |

## Explanation

Lower validation loss means the student assigned more probability to the saved
reference responses. SQL examples were longer, so 95% of example draws produced
more than 95% of input tokens. The later [execution evaluation](../execution/takeaways.md)
measured 1,832/3,061 matching SQL results; that is a different metric from loss.

## Limitations

One seed and eight loss-monitoring examples do not establish a robust ranking.
This run omitted direct-answer SQL supervision. Whole examples crossed the
requested token budget by 105 tokens. An earlier checkpoint used different data
and a different schedule, so it is not an equal-budget control.

## Next experiment

Measure generated SQL, budget adherence and abstention. Then test restoring the
missing direct-answer targets in a fresh, matched training run.

## Sources

Checkpoint: `sft/runs/qwen-c200-muon-8m-20261213-v1/latest.pt` on the volume above.
[Training history](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sql-finetuning/runs/mdforrws),
[Modal training run](https://modal.com/apps/ansh251/main/ap-DwSsKMvTLGsoNHV73hgpeB).
