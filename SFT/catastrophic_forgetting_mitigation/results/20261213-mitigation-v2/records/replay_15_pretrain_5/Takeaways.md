# replay_15_pretrain_5

## Question

Can this configuration acquire high-thinking behavior while retaining no/low SQL and abstention?

## Prediction

Replay may best retain old behavior; adapters and weight blends may trade acquisition for retention. These were unmeasured predictions.

## Controlled settings

```json
{
  "name": "replay_15_pretrain_5",
  "family": "replay",
  "high": 0.8,
  "old": 0.15,
  "pretrain": 0.05,
  "lr": 0.004242640687119286,
  "optimizer": "muon",
  "pretrain_path": "/vol/sft/catastrophic_forgetting_mitigation/pretraining_pool.json",
  "pretrain_sha256": "87e1dbdcbe24fc095ba14482a94a5d65b4dc56f2e0d5e3f39f1858c2e88629ed"
}
```

Same Stage 1 initializer, tokenizer, context, held-out questions and MySQL fixtures. Training arms use 8M input tokens and seed 42.

## Measured results

| Request | N | SQL/result or abstention proxy | Budget adherence | Format adherence | Strict success |
|---|---:|---:|---:|---:|---:|
| sql/zero | 576 | 59.72% | 98.96% | 98.78% | 59.72% |
| sql/low | 576 | 57.29% | 72.22% | 98.96% | 44.79% |
| sql/high | 576 | 56.25% | 98.26% | 98.26% | 56.25% |
| abstention/zero | 300 | 92.00% | 100.00% | 92.00% | 92.00% |
| abstention/low | 300 | 99.00% | 99.33% | 99.00% | 99.00% |

## Explanation

High-thinking strict success is 56.25%; mean no/low strict success is 52.26%.
A configuration that preserves old outputs but fails high-format acquisition has not solved both tasks.
Paired correct-to-wrong and wrong-to-correct counts are retained in results.json; net accuracy alone can hide individual failures.

Actual training exposure and update-only timing (excludes loading, exports, inference and CPU judgment):

```json
{
  "updates": 244,
  "input_tokens": 8000243,
  "measured_update_seconds": 474.42902147800027,
  "actual_source_input_tokens": {
    "high": 6400136,
    "old": 1200006,
    "pretrain": 400101
  },
  "actual_source_supervised_tokens": {
    "high": 4322729,
    "old": 581222,
    "pretrain": 399612
  },
  "fraction_updates_clipped": 0.028688524590163935
}
```

Budget-marker instruction sensitivity (JS, nats): 1.098594.
The diagnostic JSON separates fixed old-response NLL into format, reasoning and SQL, records relative layer drift, and reports fixed-training-batch gradient cosines.
These measurements support explanations but do not identify a unique cause by themselves.

On the matched 48-question intervention subset, free SQL accuracy was 56.25% and accuracy after supplying the SQL-only opening was 56.25%.
Only SQL accuracy is interpretable here: the supplied prefix mechanically fixes part of the format. This is a scaffolding intervention, not an ordinary benchmark improvement.

## Limitations

One training seed; reused validation panel; one populated fixture per SQL question. Abstention is a lexical missing-context proxy. Gradient probes use two fixed training examples per task and are illustrative, not population estimates.
Replay changes high-data exposure at fixed total tokens; LoRA recipes also change optimizer/update parameterization. Adapter base weights being frozen does not ensure retention with the adapter active.

## Next experiment

Inspect the acquisition/retention tradeoff. Confirm small differences with another seed before making a strong ranking claim.
