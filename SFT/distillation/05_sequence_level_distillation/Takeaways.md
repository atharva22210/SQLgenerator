# Sequence-level distillation and reasoning termination

## Question

Can the 50M student learn from Qwen scores while retaining the ability to end its reasoning?

## Prediction

Comparing four answers to the same prompt may stabilize training. A frozen SFT reference may further reduce drift.

## Controlled settings

Each experiment folder contains its implementation, README and detailed takeaways. Follow them in order.

| Experiment | Change | Evidence |
|---|---|---|
| [Single-path scoring](sequence_level/README.md) | Score the rendered response with Qwen and the sampled path with the student | [Failure analysis](sequence_level/Takeaways.md) |
| [Grouped rollouts](grouped_reverse/README.md) | Compare four responses per prompt and penalize truncation | [Control pilot](grouped_reverse/Takeaways.md) |
| [SFT reference KL](grouped_reverse_kl/README.md) | Add a conditional KL penalty with β = 0.02 | [Comparison](grouped_reverse_kl/Takeaways.md) |

## Measured results

The grouped control stopped at 40,008 tokens. The [Type D grouped KL run](grouped_reverse_kl/Takeaways.md)
reached 250,978. On the original 3,061 SQL questions, accuracy fell from
1,869 correct (61.06%) to 1,729 (56.48%). On the separate 1,728-case panel,
SQL truncations fell from 16 to 2.

## Explanation

Questions with grouped reference queries accounted for 101 of 140 net losses.
Supplying the original reasoning restored 34 of 38 selected thinking failures
with the trained SQL generator fixed. The [reward audit](grouped_reverse_kl/TraceRewardTakeaways.md)
found no consistent preference for missing operations across checkpoints.

## Limitations

Only one variant reached 250K. The effect of the reference penalty alone remains unknown.

## Next experiment

Test withholding positive policy weights from SQL that fails execution verification.
The [evaluation and proposed comparison](grouped_reverse_kl/Takeaways.md#next-experiment)
specify the controls and the limitations of that rule.
