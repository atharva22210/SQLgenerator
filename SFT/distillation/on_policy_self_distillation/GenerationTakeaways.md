# Independent generation with privileged context

## Question

Does a frozen 50M SFT checkpoint generate better SQL when its training
prompt includes a pruned schema, the reference's operations, or a masked
SQL skeleton?

## Prediction

Before inference, we expected schema pruning to help most where it removed
irrelevant tables. Operation and skeleton hints could reduce uncertainty
about query structure if the checkpoint understood the additional fields.

## Controlled settings

One fixed panel of 128 distinct training families, with 32 questions per
thinking budget. Each condition uses the same 50M SFT checkpoint, per-row
seed, temperature (0.8), top-p (0.95), 768-token cap, ordinary task and
MySQL fixtures. We measure execution matches separately from format,
length, truncation, and joint acceptance. See the [pilot protocol](README.md).

## Measured results

Each budget column shows SQL matches out of 32. The remaining counts use
the full 128 questions. Gains and losses are paired against the ordinary
prompt. Acceptance requires SQL, format, and length to pass.

| Context | Zero | Low | Medium | High | SQL correct | Gains | Losses | Accepted | Format | Length | Cap hits | Weak matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ordinary | 15/32 | 21/32 | 12/32 | 8/32 | 56 | 0 | 0 | 52 | 128 | 121 | 0 | 12 |
| schema | 17/32 | 20/32 | 10/32 | 11/32 | 58 (+1.56 pp) | 8 | 6 | 56 | 128 | 123 | 0 | 14 |
| operations | 15/32 | 21/32 | 10/32 | 7/32 | 53 (-2.34 pp) | 4 | 7 | 49 | 128 | 121 | 0 | 11 |
| skeleton | 8/32 | 16/32 | 12/32 | 10/32 | 46 (-7.81 pp) | 11 | 21 | 41 | 124 | 113 | 2 | 8 |

Schema pruning removed columns on 77 questions and removed tables only on
three. The other 48 retained their original schema. On the 80 changed
inputs, ordinary generation matched 35 references and pruned generation
matched 38, with eight gains and five losses. Excluding empty and all-NULL
matches, those counts were 30 and 31. Across the full panel, the ordinary and
schema contexts both had 44 matches after excluding weak matches.

The completed run took 3 min 35 sec in the orchestrator. The four generation
stages took about 112 seconds combined, including one vLLM model load, and
the native prefix scorer took about 10 seconds. The fixed panel had already
been prepared when the run resumed after a window-function parser fix.

[Aggregate data](hint-pilot-128-summary.json) · [Modal pilot](https://modal.com/apps/ansh251/main/ap-q1uos2BR4ST1BjiZwivRMQ) · [Four-prompt smoke test](https://modal.com/apps/ansh251/main/ap-4FobAFOtEAKw3rJlg5NwKE)

## Explanation

Only the pruned schema improved the raw execution count. Its two-match gain
was accompanied by two additional weak matches in the aggregate and gains
and losses across budgets. The hypothesis that removing distractors helps
is plausible on specific questions. This sample gives limited support for a
general execution improvement. The operations and skeleton prompts lost
more correct outputs than they rescued. Skeleton conditioning also had the
most length failures and the only output-cap hits. The different prompt
format may have made the task harder for this checkpoint.

## Limitations

This pilot uses one sampled answer per context and question. The panel is
from the training pool and measures privileged inference on those examples.
A match on one fixture is weaker than semantic equivalence, especially for
empty or all-NULL results.

## Next experiment

Carry schema pruning forward to a paired continuation check on ordinary
student prefixes where pruning changes the schema. Also test a second
training-only panel or more decoding seeds to see whether its small execution
gain repeats. The [shared-prefix results](PrefixTakeaways.md) explain why
schema pruning is the candidate worth checking first.
