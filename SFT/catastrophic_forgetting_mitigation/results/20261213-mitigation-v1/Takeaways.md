# Catastrophic forgetting mitigation

Measured comparison; one seed. Strict success requires correct output, thinking-budget adherence and format adherence.

| Configuration | High strict success | Mean no/low strict success |
|---|---:|---:|
| naive_stage2 | 53.30% | 0.00% |
| stage1 | 0.00% | 57.29% |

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
