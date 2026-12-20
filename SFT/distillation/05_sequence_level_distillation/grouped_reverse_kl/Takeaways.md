# Original-SFT KL anchor: termination recovery comparison

## Question

Does adding a fixed original-SFT reference KL term preserve reasoning termination
and previous behavior better than the same grouped objective without that term?

## Prediction

The KL variant may reduce closing-thinking probability drift, excessive length
and retention losses. Too much anchoring could restrict SQL improvement. These
are predictions, not measured results.

## Controlled settings

Same original-SFT starts, frozen Qwen teacher, frozen TRAIN reward calibration,
prompt mixture, 2×4 rollouts, cap1536, AdamW2e-5/clip1, 60K warmup/2M horizon.
Only the new variant adds beta=.02 times sequence-summed conditional native
student||original-SFT KL averaged over eight paths. No auxiliary CE.
See [implementation and artifacts](README.md).

## Measured results

Validation: 382 repository tests run successfully (one skipped), including
17 grouped-objective/reference-KL tests. The Modal app imports successfully.
The initial sandboxed full-suite attempt was blocked by local socket/shared
memory restrictions in unrelated tests; rerunning with those facilities
available passed. The previous control was paused after six pilot updates.
Remote smoke/pilot measurements and held-out evaluation are pending; no SQL
gain is claimed.

The authorized comparison was launched on Modal:
https://modal.com/apps/ansh251/main/ap-GYjwJ1QlyeMj5cdw6DGHbX
under label `termination-recovery-kl002-20261220-v1`. The durable coordinator
finishes the saved no-KL control, then runs the fresh KL smoke/pilot and paired
evaluation. No automatic 250K screen is enabled.

## Explanation

Within-group rewards alone do not anchor the policy to its starting behavior.
The new frozen-reference term directly opposes local next-token distribution
drift. It does not by itself guarantee completion or correctness. Inspect
gradient contributions, fixed-prefix probabilities and paired execution results
together when interpreting any observed changes.

## Limitations

One seed, a provisional coefficient and only 25 pilot updates. Same-prefix KL
does not provide the full sequence-KL gradient. Native KL needs no tokenizer
alignment; Qwen scoring still uses the canonical cross-tokenizer path surrogate.
The frozen panel supplies no medium SQL or independent OOD result. Calibration
is finite and pooled by budget. TRAIN probes are not held-out accuracy.

## Next experiment

Complete control and KL pilots and existing evaluation, report the comparison,
then await review before any 250K screen. Keep all earlier checkpoints.
