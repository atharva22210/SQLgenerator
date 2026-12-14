# soup_best_two_lora

## Question

Can this configuration acquire high-thinking behavior while retaining no/low SQL and abstention?

## Prediction

Replay may best retain old behavior; adapters and weight blends may trade acquisition for retention. These were unmeasured predictions.

## Controlled settings

```json
{
  "family": "weight_merging",
  "name": "soup_best_two_lora",
  "sources": [
    "/vol/sft/runs/mitigation-20261213-mitigation-v2-lora_all_r16_lr5e-5/latest.pt",
    "/vol/sft/runs/mitigation-20261213-mitigation-v2-lora_all_r16_lr1e-3/latest.pt"
  ],
  "weights": [
    0.5,
    0.5
  ]
}
```

Same Stage 1 initializer, tokenizer, context, held-out questions and MySQL fixtures. Training arms use 8M input tokens and seed 42.

## Measured results

| Request | N | SQL/result or abstention proxy | Budget adherence | Format adherence | Strict success |
|---|---:|---:|---:|---:|---:|
| sql/zero | 576 | 58.16% | 98.96% | 98.96% | 58.16% |
| sql/low | 576 | 55.56% | 3.30% | 0.00% | 0.00% |
| sql/high | 576 | 54.51% | 97.05% | 97.05% | 54.51% |
| abstention/zero | 300 | 90.00% | 99.67% | 90.00% | 90.00% |
| abstention/low | 300 | 0.00% | 100.00% | 0.00% | 0.00% |

## Explanation

High-thinking strict success is 54.51%; mean no/low strict success is 29.08%.
A configuration that preserves old outputs but fails high-format acquisition has not solved both tasks.
Paired correct-to-wrong and wrong-to-correct counts are retained in results.json; net accuracy alone can hide individual failures.

Budget-marker instruction sensitivity (JS, nats): 0.637277.
The diagnostic JSON separates fixed old-response NLL into format, reasoning and SQL, records relative layer drift, and reports fixed-training-batch gradient cosines.
These measurements support explanations but do not identify a unique cause by themselves.

On the matched 48-question intervention subset, free SQL accuracy was 54.17% and accuracy after supplying the SQL-only opening was 54.17%.
Only SQL accuracy is interpretable here: the supplied prefix mechanically fixes part of the format. This is a scaffolding intervention, not an ordinary benchmark improvement.

## Limitations

One training seed; reused validation panel; one populated fixture per SQL question. Abstention is a lexical missing-context proxy. Gradient probes use two fixed training examples per task and are illustrative, not population estimates.
Replay changes high-data exposure at fixed total tokens; LoRA recipes also change optimizer/update parameterization. Adapter base weights being frozen does not ensure retention with the adapter active.

## Next experiment

Inspect the acquisition/retention tradeoff. Confirm small differences with another seed before making a strong ranking claim.
