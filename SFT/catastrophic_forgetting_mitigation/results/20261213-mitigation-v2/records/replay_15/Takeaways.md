# replay_15

## Question

Can this configuration acquire high-thinking behavior while retaining no/low SQL and abstention?

## Prediction

Replay may best retain old behavior; adapters and weight blends may trade acquisition for retention. These were unmeasured predictions.

## Controlled settings

```json
{
  "name": "replay_15",
  "family": "replay",
  "high": 0.85,
  "old": 0.15,
  "pretrain": 0.0,
  "lr": 0.004242640687119286,
  "optimizer": "muon"
}
```

Same Stage 1 initializer, tokenizer, context, held-out questions and MySQL fixtures. Training arms use 8M input tokens and seed 42.

## Measured results

| Request | N | SQL/result or abstention proxy | Budget adherence | Format adherence | Strict success |
|---|---:|---:|---:|---:|---:|
| sql/zero | 576 | 56.60% | 99.65% | 99.65% | 56.60% |
| sql/low | 576 | 54.69% | 70.83% | 99.31% | 41.84% |
| sql/high | 576 | 56.94% | 99.65% | 99.65% | 56.94% |
| abstention/zero | 300 | 91.00% | 100.00% | 91.00% | 91.00% |
| abstention/low | 300 | 99.33% | 99.33% | 99.33% | 99.33% |

## Explanation

High-thinking strict success is 56.94%; mean no/low strict success is 49.22%.
A configuration that preserves old outputs but fails high-format acquisition has not solved both tasks.
Paired correct-to-wrong and wrong-to-correct counts are retained in results.json; net accuracy alone can hide individual failures.

Actual training exposure and update-only timing (excludes loading, exports, inference and CPU judgment):

```json
{
  "updates": 244,
  "input_tokens": 8000065,
  "measured_update_seconds": 507.9645644860003,
  "actual_source_input_tokens": {
    "high": 6800059,
    "old": 1200006,
    "pretrain": 0
  },
  "actual_source_supervised_tokens": {
    "high": 4592831,
    "old": 581222,
    "pretrain": 0
  },
  "fraction_updates_clipped": 0.012295081967213115
}
```

Budget-marker instruction sensitivity (JS, nats): 1.098605.
The diagnostic JSON separates fixed old-response NLL into format, reasoning and SQL, records relative layer drift, and reports fixed-training-batch gradient cosines.
These measurements support explanations but do not identify a unique cause by themselves.

On the matched 48-question intervention subset, free SQL accuracy was 52.08% and accuracy after supplying the SQL-only opening was 56.25%.
Only SQL accuracy is interpretable here: the supplied prefix mechanically fixes part of the format. This is a scaffolding intervention, not an ordinary benchmark improvement.

## Limitations

One training seed; reused validation panel; one populated fixture per SQL question. Abstention is a lexical missing-context proxy. Gradient probes use two fixed training examples per task and are illustrative, not population estimates.
Replay changes high-data exposure at fixed total tokens; LoRA recipes also change optimizer/update parameterization. Adapter base weights being frozen does not ensure retention with the adapter active.

## Next experiment

Inspect the acquisition/retention tradeoff. Confirm small differences with another seed before making a strong ranking claim.
