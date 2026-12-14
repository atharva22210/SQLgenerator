# merge_stage2_0p7

## Question

Can this configuration acquire high-thinking behavior while retaining no/low SQL and abstention?

## Prediction

Replay may best retain old behavior; adapters and weight blends may trade acquisition for retention. These were unmeasured predictions.

## Controlled settings

```json
{
  "family": "weight_merging",
  "name": "merge_stage2_0p7",
  "sources": [
    "/vol/sft/runs/sequential-forgetting-20261213-no-low-to-high-01-stage1_no_and_low_thinking/latest.pt",
    "/vol/sft/runs/sequential-forgetting-20261213-no-low-to-high-01-stage2_high_thinking/latest.pt"
  ],
  "weights": [
    0.30000000000000004,
    0.7
  ]
}
```

Same Stage 1 initializer, tokenizer, context, held-out questions and MySQL fixtures. Training arms use 8M input tokens and seed 42.

## Measured results

| Request | N | SQL/result or abstention proxy | Budget adherence | Format adherence | Strict success |
|---|---:|---:|---:|---:|---:|
| sql/zero | 576 | 55.73% | 0.00% | 0.00% | 0.00% |
| sql/low | 576 | 56.42% | 0.69% | 0.00% | 0.00% |
| sql/high | 576 | 55.90% | 99.65% | 99.65% | 55.90% |
| abstention/zero | 300 | 0.00% | 0.00% | 0.00% | 0.00% |
| abstention/low | 300 | 0.00% | 99.00% | 0.00% | 0.00% |

## Explanation

High-thinking strict success is 55.90%; mean no/low strict success is 0.00%.
A configuration that preserves old outputs but fails high-format acquisition has not solved both tasks.
Paired correct-to-wrong and wrong-to-correct counts are retained in results.json; net accuracy alone can hide individual failures.

Budget-marker instruction sensitivity (JS, nats): 0.000414.
The diagnostic JSON separates fixed old-response NLL into format, reasoning and SQL, records relative layer drift, and reports fixed-training-batch gradient cosines.
These measurements support explanations but do not identify a unique cause by themselves.

On the matched 48-question intervention subset, free SQL accuracy was 60.42% and accuracy after supplying the SQL-only opening was 56.25%.
Only SQL accuracy is interpretable here: the supplied prefix mechanically fixes part of the format. This is a scaffolding intervention, not an ordinary benchmark improvement.

## Limitations

One training seed; reused validation panel; one populated fixture per SQL question. Abstention is a lexical missing-context proxy. Gradient probes use two fixed training examples per task and are illustrative, not population estimates.
Replay changes high-data exposure at fixed total tokens; LoRA recipes also change optimizer/update parameterization. Adapter base weights being frozen does not ensure retention with the adapter active.

## Next experiment

Inspect the acquisition/retention tradeoff. Confirm small differences with another seed before making a strong ranking claim.
