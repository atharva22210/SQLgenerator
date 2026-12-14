# replay_15_pretrain_5-2m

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
  "pretrain_sha256": "87e1dbdcbe24fc095ba14482a94a5d65b4dc56f2e0d5e3f39f1858c2e88629ed",
  "evaluation_tokens": 2000000
}
```

Same Stage 1 initializer, tokenizer, context, held-out questions and MySQL fixtures. Training arms use 8M input tokens and seed 42.

## Measured results

| Request | N | SQL/result or abstention proxy | Budget adherence | Format adherence | Strict success |
|---|---:|---:|---:|---:|---:|
| sql/zero | 576 | 53.65% | 98.26% | 97.92% | 53.65% |
| sql/low | 576 | 52.78% | 64.24% | 97.92% | 39.06% |
| sql/high | 576 | 50.17% | 97.92% | 97.92% | 50.17% |
| abstention/zero | 300 | 92.00% | 100.00% | 92.00% | 92.00% |
| abstention/low | 300 | 90.00% | 96.67% | 90.00% | 90.00% |

## Explanation

High-thinking strict success is 50.17%; mean no/low strict success is 46.35%.
A configuration that preserves old outputs but fails high-format acquisition has not solved both tasks.
Paired correct-to-wrong and wrong-to-correct counts are retained in results.json; net accuracy alone can hide individual failures.

Budget-marker instruction sensitivity (JS, nats): 1.098577.
The diagnostic JSON separates fixed old-response NLL into format, reasoning and SQL, records relative layer drift, and reports fixed-training-batch gradient cosines.
These measurements support explanations but do not identify a unique cause by themselves.

## Limitations

One training seed; reused validation panel; one populated fixture per SQL question. Abstention is a lexical missing-context proxy. Gradient probes use two fixed training examples per task and are illustrative, not population estimates.
Replay changes high-data exposure at fixed total tokens; LoRA recipes also change optimizer/update parameterization. Adapter base weights being frozen does not ensure retention with the adapter active.

## Next experiment

Inspect the acquisition/retention tradeoff. Confirm small differences with another seed before making a strong ranking claim.
