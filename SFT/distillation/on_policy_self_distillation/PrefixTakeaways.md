# Next-token likelihood on shared ordinary rollouts

## Question

How do three training-only hints change the frozen checkpoint's probabilities
on the answer tokens encountered by the ordinary 50M model?

## Prediction

A pruned schema could improve the likelihood of SQL tokens when the
ordinary response uses the relevant schema. Hints supplying SQL structure
could also decrease the likelihood of sampled SQL in failures. The sign
may vary by response region and execution outcome.

## Controlled settings

The ordinary condition generates each response once. The native frozen
checkpoint scores those same IDs under the ordinary, schema, operation and
skeleton prompts. A causal forward pass uses each context's own prompt
length to index the same answer position. NLL is token-weighted in nats
at temperature 1. Results include both matched and failed ordinary rollouts.
See the [pilot protocol](README.md).

## Measured results

Each delta is hinted NLL minus ordinary NLL, in nats per token, on the
same rollout IDs. Positive values mean the frozen model assigned lower
probability to the student-emitted tokens under the hint.

| Region | Tokens | Ordinary NLL | Schema Δ | Operations Δ | Skeleton Δ |
|---|---:|---:|---:|---:|---:|
| completion | 13,481 | 0.13939 | +0.01753 | +0.01047 | +0.02866 |
| budget | 896 | 0.00002 | -0.00000 | +0.00001 | +0.00001 |
| think_open | 96 | 0.00051 | -0.00001 | +0.00009 | +0.00004 |
| thinking | 6,747 | 0.20070 | +0.01462 | +0.01532 | +0.02246 |
| think_close | 96 | 0.04167 | -0.00180 | -0.00738 | +0.00738 |
| sql_open | 128 | 0.00028 | +0.00024 | +0.00047 | +0.01388 |
| sql | 5,038 | 0.10330 | +0.02737 | +0.00760 | +0.04612 |
| sql_close | 128 | 0.00383 | -0.00071 | +0.00101 | -0.00014 |
| eos | 128 | 0.00001 | +0.00000 | -0.00000 | +0.00000 |
| whitespace | 224 | 0.00002 | +0.00000 | +0.00000 | +0.00001 |

The following breakdown groups tokens by whether the ordinary response
matched the reference on MySQL.

| Ordinary rollout outcome | SQL tokens | Ordinary SQL NLL | Schema Δ | Operations Δ | Skeleton Δ |
|---|---:|---:|---:|---:|---:|
| Matched | 1,775 | 0.06884 | -0.00040 | +0.00875 | +0.06619 |
| Failed | 3,263 | 0.12205 | +0.04247 | +0.00698 | +0.03521 |

All 128 ordinary rollouts reached EOS. All regions sum to 13,481 tokens
when the completion aggregate is excluded. The aggregate data preserves
the additional per-budget metrics and full numerical precision.

[Aggregate data](hint-pilot-128-summary.json) · [Modal pilot](https://modal.com/apps/ansh251/main/ap-q1uos2BR4ST1BjiZwivRMQ) · [Four-prompt smoke test](https://modal.com/apps/ansh251/main/ap-4FobAFOtEAKw3rJlg5NwKE)

## Explanation

Schema pruning raised pooled SQL NLL by 0.0274 nats per token. The increase
came from tokens in ordinary SQL failures. It was nearly flat on matches.
This is consistent with the pruned context disagreeing more with sampled
failed SQL while largely preserving its support for matched SQL. Operations
changed SQL NLL in both groups in the same direction, and the skeleton
raised NLL most on matched SQL.

Every hint also raised thinking-token NLL. Thinking contributed 6,747 of
the 13,481 positions. This makes the breakdown important if a future
distillation run averages its loss over the entire completion.

## Limitations

NLL measures the probability of the sampled tokens. It does not locate
the decision that caused a failed query or establish the quality of a
different continuation. A matching query can have valid alternatives.
Longer rollouts contribute more tokens to the aggregate.

## Next experiment

Compare schema pruning and the ordinary context on continuations from the
same student prefixes. An initial comparison can branch at the SQL opening
tag and, separately, after a short SQL prefix. Verify the completed queries
and track empty or all-NULL matches separately. This tests whether the
hint's disagreement translates into more successful continuations before
training with its distributions.
