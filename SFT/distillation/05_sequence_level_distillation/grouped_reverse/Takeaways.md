# Grouped reverse distillation: termination recovery

## Question

Can per-budget frozen reward calibration, within-prompt relative advantages,
and an uncentered completion penalty prevent the earlier reasoning-exit collapse?

## Prediction

Raw-gradient variance and repetition may decrease; closing-thinking probabilities
and completion may be preserved. SQL accuracy improvement is unmeasured.

## Controlled settings

Original unchanged SFT student, existing frozen Qwen teacher and canonical
single-path score, fixed temperature 1 / no beams, AdamW peak LR 2e-5 and clip 1.
Same 5% abstention prompt mix and SQL shares 15/25/25/35%. Two distinct prompts,
four independent draws each. Frozen per-budget calibration from original TRAIN
draws; completed z-rewards clipped [-5,5], truncations -6. Group population std
floor .25; failure penalty coefficient .5. No CE/SFT or reference KL.
[Protocol and assumptions](README.md).

## Measured results

Validation: 378 repository tests passed (one skipped), including 13 focused
grouped-objective tests. The Modal app imports successfully.

Calibration initially paused before any optimizer update when a completed native
BPE path contained malformed UTF-8. Teacher scoring now uses ordinary tokenizer
decoding; student likelihood still uses the unchanged sampled IDs. Replacement
characters are logged. Previously saved strict-UTF-8 draws are reused only after
verifying their decoded text is unchanged. Calibration remains unfrozen until all
128 TRAIN draws complete and each budget has at least 16 completed responses.

Seven fixed TRAIN generation probes cover all four SQL budgets and all three
abstention budgets. These diagnose behavior; they are not SQL execution results.
The first session paused after six updates. The resumed control completed all
25 updates with 40,008 rollout-associated tokens and zero truncations in 200
training responses. The entire pilot was within warmup. Held-out results remain pending.

Source on Modal volume `sqlgen-sft-data` is
`/sft/runs/grouped-termination-recovery-20261220-v1-pilot/history.jsonl`.

## Explanation

All eight trajectories enter the loss. Relative advantages are isolated by
prompt. The uncentered failure term retains a gradient even when four capped
responses have identical rewards and zero group advantages. Fixed-prefix
checks distinguish losing the reasoning exit from losing EOS after a complete
answer. These are hypotheses to measure, not established improvements.

## Limitations

Frozen finite TRAIN calibration may have noisy budget statistics and is pooled
across SQL/abstention within each budget. Canonical likelihoods and the changed
surrogate are not exact text-level reverse KL. Group normalization can suppress
learning when all four successful rewards saturate at the same clip value.
The failure penalty can also suppress useful prefixes shared with failed paths.
The current eval panel does not supply medium SQL or independent OOD metrics.
One seed and a 25-update pilot do not establish scalable quality gains.

## Next experiment

Compare against the [KL pilot](../grouped_reverse_kl/Takeaways.md) and review paired SQL results before scaling.
