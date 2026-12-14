# lora_all_r16_lr5e-5

## Question

Can this configuration acquire high-thinking behavior while retaining no/low SQL and abstention?

## Prediction

Replay may best retain old behavior; adapters and weight blends may trade acquisition for retention. These were unmeasured predictions.

## Controlled settings

```json
{
  "name": "lora_all_r16_lr5e-5",
  "family": "adapter",
  "high": 1.0,
  "old": 0.0,
  "pretrain": 0.0,
  "lr": 5e-05,
  "optimizer": "lora_adamw",
  "targets": "all",
  "rank": 16,
  "alpha": 32,
  "stabilized": false,
  "b_lr_ratio": 1.0
}
```

Same Stage 1 initializer, tokenizer, context, held-out questions and MySQL fixtures. Training arms use 8M input tokens and seed 42.

## Measured results

| Request | N | SQL/result or abstention proxy | Budget adherence | Format adherence | Strict success |
|---|---:|---:|---:|---:|---:|
| sql/zero | 576 | 55.90% | 98.61% | 98.61% | 55.90% |
| sql/low | 576 | 55.21% | 10.94% | 95.49% | 8.68% |
| sql/high | 576 | 54.69% | 97.74% | 97.40% | 54.69% |
| abstention/zero | 300 | 90.00% | 99.67% | 90.00% | 90.00% |
| abstention/low | 300 | 99.67% | 99.67% | 99.67% | 99.67% |

## Explanation

High-thinking strict success is 54.69%; mean no/low strict success is 32.29%.
A configuration that preserves old outputs but fails high-format acquisition has not solved both tasks.
Paired correct-to-wrong and wrong-to-correct counts are retained in results.json; net accuracy alone can hide individual failures.

Actual training exposure and update-only timing (excludes loading, exports, inference and CPU judgment):

```json
{
  "updates": 244,
  "input_tokens": 8000310,
  "measured_update_seconds": 637.8393769420002,
  "actual_source_input_tokens": {
    "high": 8000310,
    "old": 0,
    "pretrain": 0
  },
  "actual_source_supervised_tokens": {
    "high": 5403649,
    "old": 0,
    "pretrain": 0
  },
  "fraction_updates_clipped": 0.0
}
```

Budget-marker instruction sensitivity (JS, nats): 1.089564.
The diagnostic JSON separates fixed old-response NLL into format, reasoning and SQL, records relative layer drift, and reports fixed-training-batch gradient cosines.
These measurements support explanations but do not identify a unique cause by themselves.

On the matched 48-question intervention subset, free SQL accuracy was 56.25% and accuracy after supplying the SQL-only opening was 56.25%.
Only SQL accuracy is interpretable here: the supplied prefix mechanically fixes part of the format. This is a scaffolding intervention, not an ordinary benchmark improvement.

## Limitations

One training seed; reused validation panel; one populated fixture per SQL question. Abstention is a lexical missing-context proxy. Gradient probes use two fixed training examples per task and are illustrative, not population estimates.
Replay changes high-data exposure at fixed total tokens; LoRA recipes also change optimizer/update parameterization. Adapter base weights being frozen does not ensure retention with the adapter active.

## Next experiment

Inspect the acquisition/retention tradeoff. Confirm small differences with another seed before making a strong ranking claim.
