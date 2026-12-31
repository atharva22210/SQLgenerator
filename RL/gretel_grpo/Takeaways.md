# Does Gretel-only GRPO improve held-out Gretel SQL?

## Question

How much does the existing dynamic GRPO recipe improve Gretel execution
accuracy when every training visit comes from Gretel?

## Prediction

Unmeasured before training. Expect a clearer increase in Pass@1 than Pass@8,
as in the mixed-source run. The Gretel-only cycle has fewer visits, so the
historical mixed run is a reference for the outcome, with a different
training budget.

## Controlled settings

- One cycle from the original SFT-1 checkpoint, using the 1,200 frozen Gretel
  training questions. Keep the historical shuffled relative order and rotate
  through four thinking budgets. Expect 4,800 question–budget visits over 76
  optimizer updates.
- Binary execution reward, temperature 1.0 and eight initial answers. Add
  two answers at a time to complete constant-reward groups up to 16 answers.
  Keep the shared learner, AdamW at peak learning rate 1e-5, and KL weight
  0.01 against frozen SFT-1.
- Use one Modal A10 and the corrected MySQL verifier. Estimate roughly
  75–95 minutes, including final inference, with a 105-minute launcher budget.
- Measure greedy accuracy after each pass. At the last checkpoint generate
  eight draws per pair on all 167 held-out Gretel questions at four budgets.
  Compare Pass@1 and Pass@8 against the archived, corrected SFT-1 and adaptive
  mixed-run rewards on the common question–budget pairs.

## Measured results

All 76 updates completed on one A10. The worker took 72.4 minutes including
evaluation, with 58.7 minutes in training updates. The 4,800 training visits
generated 52,226 answers, including 13,826 top-up answers. One group was
excluded from optimization because a verdict was unavailable. Peak PyTorch
memory was 7.58 GiB.

| Held-out Gretel result | SFT-1 | Mixed adaptive GRPO | Gretel-only adaptive GRPO |
| --- | ---: | ---: | ---: |
| Greedy, 664 matched pairs | 54.67% (363) | 59.94% (398) | 60.24% (400) |
| Pass@1, 5,336 matched draws | 37.61% (2,007) | 48.20% (2,572) | 49.10% (2,620) |
| Pass@8, 667 matched pairs | 69.87% (466) | 71.96% (480) | 72.56% (484) |

On the full 668-pair panel, final greedy accuracy was 59.88% (400/668),
Pass@1 was 49.03%, and Pass@8 was 72.46%. All final verdicts were available.
Greedy matched accuracy after the four passes was 58.28%, 59.04%, 60.84%,
and 60.24%.

## Explanation

Against SFT-1, Pass@1 improved by 11.49 percentage points and Pass@8 by
2.70 points. In eight draws, 49 matched pairs moved from zero to at least
one correct answer and 31 moved the other way. The paired question-bootstrap
95% interval for the Pass@8 gain was −0.30 to +5.71 points. The result fits
the prediction of a larger gain in single-answer reliability.

Relative to mixed adaptive GRPO, the Gretel-only run gained 0.90 points
of Pass@1 and 0.60 points of Pass@8. The paired 95% interval for the Pass@8
difference was −1.95 to +3.29 points.

## Limitations

One training seed. The historical mixed cycle used more training visits
and the earlier training verifier. These results compare completed runs
with different compute budgets. The Greedy comparison excludes the four
budget variants of one Gretel question affected by the historical
ordering rule. The sampled comparison uses the corrected archives and
excludes one pair with an unavailable SFT-1 verdict.

## Next experiment

This completes the requested Gretel-only cycle.

## Run record

Run ID `20261231-gretel-t1-adaptive` uses one detached A10 worker. The
earlier launch attempts ended during setup, before optimizer updates.

[Modal run](https://modal.com/apps/rl-exp/main/ap-WKDKLf0Qyw21n7KmjT6nY0)

The checkpoint and evaluation artifacts are written to
`sqlgen-sft-data:/rl_experiments/grpo-gretel-only/20261231-gretel-t1-adaptive/`.
The launcher downloaded the validation and paired comparison to
`artifacts/rl/gretel_grpo/20261231-gretel-t1-adaptive/`. Rebuild the report
with `python -m RL.gretel_grpo.report 20261231-gretel-t1-adaptive`.
