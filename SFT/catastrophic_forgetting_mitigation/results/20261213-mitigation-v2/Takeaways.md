# Catastrophic forgetting mitigation

Measured validation comparison; one seed. SQL accuracy measures MySQL result correctness. Adherence means thinking-length adherence, including the required presence or absence of a thinking block. It is separate from format adherence and SQL correctness.

| Configuration | Zero SQL accuracy | Low SQL accuracy | High SQL accuracy | Zero adherence | Low adherence |
|---|---:|---:|---:|---:|---:|
| lora_all_r16_lr1e-3 | 59.38% | 56.77% | 57.47% | 99.31% | 0.17% |
| lora_all_r16_lr3e-4 | 58.16% | 52.26% | 52.60% | 98.96% | 0.69% |
| lora_all_r16_lr5e-5 | 55.90% | 55.21% | 54.69% | 98.61% | 10.94% |
| lora_all_r64 | 58.16% | 53.65% | 55.21% | 98.96% | 1.39% |
| lora_attention_r16 | 58.16% | 48.96% | 49.83% | 99.13% | 4.69% |
| lora_plus_all_r16 | 57.64% | 54.34% | 55.56% | 98.26% | 0.87% |
| merge_stage2_0p3 | 59.38% | 58.68% | 59.55% | 99.65% | 21.01% |
| merge_stage2_0p5 | 55.90% | 57.29% | 57.99% | 36.28% | 5.38% |
| merge_stage2_0p7 | 55.73% | 56.42% | 55.90% | 0.00% | 0.69% |
| naive_stage2 | 51.74% | 53.12% | 53.30% | 0.00% | 0.00% |
| replay_15 | 56.60% | 54.69% | 56.94% | 99.65% | 70.83% |
| replay_15_pretrain_5 | 59.72% | 57.29% | 56.25% | 98.96% | 72.22% |
| replay_15_pretrain_5-2m | 53.65% | 52.78% | 50.17% | 98.26% | 64.24% |
| rslora_all_r64 | 57.47% | 57.12% | 57.47% | 99.65% | 0.17% |
| soup_best_two_lora | 58.16% | 55.56% | 54.51% | 98.96% | 3.30% |
| stage1 | 59.55% | 58.85% | 58.51% | 99.65% | 92.71% |
| wiseft_pretrained20 | 52.78% | 49.83% | 49.13% | 0.00% | 0.00% |

Each experiment has its own records/<name>/Takeaways.md, results.json and diagnostic source links.
The tradeoff figure compares validation results; selecting a configuration on this panel does not constitute an untouched test result.

## Investigating why the naive model forgot

The following probes were frozen by stable hash before inspecting mitigation failures. These complement behavioral accuracy; they do not uniquely identify a training cause.

| Fixed Stage 1 target component | Stage 1 NLL/token | Naive Stage 2 NLL/token | Change |
|---|---:|---:|---:|
| zero: format | 0.0001 | 1.3047 | +1.3046 |
| zero: sql | 0.0690 | 0.1981 | +0.1290 |
| low: format | 0.0002 | 2.6171 | +2.6169 |
| low: reasoning | 0.1003 | 0.4675 | +0.3671 |
| low: sql | 0.0364 | 0.0944 | +0.0580 |

Mean budget-marker JS across matched instructions changed from 0.654631 to 0.000002 nats.
A drop toward zero means that these three candidate budget-marker preferences became less sensitive to the requested budget. It does not mean the model ignores schemas or questions generally.
Large format-loss increases alongside smaller SQL-loss increases support substantial response-policy drift. SQL NLL is measured given a fixed old prefix; it is an imitation diagnostic, not proof that SQL knowledge was erased. Equivalent SQL rewrites can also change target likelihood.

### Local gradient interference

| Old training probe versus high probe | Stage 1 cosine | Naive Stage 2 cosine |
|---|---:|---:|
| sql/zero | 0.0187 | 0.0102 |
| sql/low | -0.0151 | -0.0122 |
| abstention/low | -0.0165 | 0.0083 |

A negative cosine indicates locally opposing raw gradients on these fixed batches. Two examples per task are illustrative only; Muon and momentum transform the actual update, so raw cosine alone cannot establish the cause of forgetting.

### SQL-prefix intervention

For the same 48 zero-thinking questions, supply only the correct budget/SQL opening, without the answer. Compare SQL execution accuracy with unconstrained generation. A recovery shows that some output capability can be recovered through scaffolding; format adherence is mechanically affected and is not counted as an improvement here.
- stage1: free 56.25%, supplied opening 56.25%, change +0.00 percentage points.
- naive_stage2: free 56.25%, supplied opening 58.33%, change +2.08 percentage points.

Largest relative parameter displacements: token_embedding=0.283, blocks.5=0.189, blocks.2=0.189, blocks.4=0.188, blocks.14=0.188.
Parameter displacement is descriptive. It does not show which layer caused the observed behavior. Replay, adapter and weight-blend comparisons provide additional interventions, with their exposure/optimizer differences explicitly retained.
