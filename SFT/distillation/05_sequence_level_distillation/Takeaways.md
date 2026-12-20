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

The grouped control completed 25 updates and 40,008 rollout-associated tokens. All 200 sampled training responses finished within the cap. At this snapshot the KL pilot and paired SQL evaluation had no published results.

## Explanation

The earlier [termination diagnostics](sequence_level/validation/termination-diagnostic.json) showed a decline in the probability of closing the reasoning block. The grouped pilot checks whether responses still reach EOS under the revised objective.

## Limitations

The control remained within the 60K-token warmup. These early completions cannot establish durable recovery or improved SQL accuracy.

## Next experiment

Compare both pilots on the same held-out MySQL panel and review before scaling to 250K tokens.
