# Does a higher decoding temperature improve Gretel Pass@8?

## Question

At fixed eight draws, does raising inference temperature from 1.0 to 1.15
help the original frozen SFT-1 checkpoint solve more held-out Gretel questions?

## Prediction

Unmeasured before inference. Higher temperature can surface occasional correct
queries on some prompts and displace correct queries on others. Expect a small
net change relative to the archived 69.9% Pass@8, with a possible drop in the
fraction of individually correct draws.

## Controlled settings

Reuse the archived [adaptive run](../full_cycle/Takeaways.md) at update 0 and
its corrected Gretel rewards as the T=1.0 baseline. Generate only T=1.15 on
one Modal A10, using the same checkpoint, 167 validation questions, four
thinking budgets, eight draws, seed assignments, response caps, and MySQL
correctness criterion. The worker verifies the frozen manifest. Estimate
5–10 GPU minutes plus verifier startup. The primary metric is paired Pass@8.
Report Pass@1 and how many groups gained or lost a correct answer. Resample
whole questions so their four budgets stay together in the uncertainty interval.

## Measured results

| Frozen SFT-1 decoding | Pass@1 | Pass@8 | Groups solved |
| --- | ---: | ---: | ---: |
| T=1.0, archived baseline | 37.61% (2,007/5,336) | 69.87% | 466/667 |
| T=1.15, new inference | 24.59% (1,312/5,336) | 60.12% | 401/667 |

The new arm generated 5,344 answers across all 668 planned pairs. One archive
pair lacked a verdict, leaving 667 matched pairs. Of these, 16 became solvable
in eight draws and 81 went from at least one correct answer to zero. The paired Pass@8
change was −9.75 percentage points, with a question-bootstrap 95% interval
of −13.21 to −6.31 points. Pass@8 fell descriptively at all four budgets.
The GPU worker recorded 594.3 seconds, including time spent waiting for
verdicts. The initial verifier readiness check recorded 178.3 seconds.

## Explanation

The drop was larger than predicted. The higher temperature occasionally
surfaced a new correct answer, but the losses outweighed those gains.
SQLGlot parseability on the matched draws fell from 4,844/5,336 (90.8%) to
3,838/5,336 (71.9%). Recorded MySQL parse failures rose from 443 to 1,322.
More malformed outputs accompanied the decline in execution correctness.

## Limitations

One checkpoint, one seed assignment, and one alternative temperature.
The archived baseline included Shop requests in some vLLM batches. The
new arm kept their Gretel prompts and seeds and omitted the Shop requests.
The interval measures variation across questions on this panel. This is a
decoding comparison on SFT-1 and provides no measurement of training at
T=1.15.

## Next experiment

Both GRPO runs are parked. This probe did not meet the Pass@8 condition for
the proposed higher-temperature arm.

## Evidence

[Modal inference run](https://modal.com/apps/rl-exp/main/ap-mPs1YSJvKyUNXdJjNsR25g)

The persistent rollouts are under
`sqlgen-sft-data:/rl_experiments/gretel-temperature-probe/20261231-111431-sft1/`.
The local copy and paired metrics are in
`artifacts/rl/gretel_temperature_probe/20261231-111431-sft1/`.
The entry point is `modal run --profile rl-exp --env main -m RL.gretel_temperature_probe.run::main`.
