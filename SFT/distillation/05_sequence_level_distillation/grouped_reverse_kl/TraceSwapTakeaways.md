# Does the original reasoning restore correct SQL?

## Question

For questions that lost only the thinking-mode answer, does supplying the original SFT trace help the 250,978-token checkpoint recover?

## Prediction

If the change in reasoning drives errors, original traces should rescue some trained-model answers and trained traces should also impair the original decoder.

## Controlled settings

[Modal run](https://modal.com/apps/ansh251/main/ap-cazA9euTwWLkrOS4i378bN) · [Inference](trace_swap.py) · [Replay checks](trace_results.py) · [Cohort selection](PairedBudgetTakeaways.md)

The original SFT checkpoint passed all 54 selected sources in both prompt modes. After training 40 lost only thinking and 14 lost only zero. Each decoder received both native response prefixes through the closing thinking tag, with no SQL block supplied. Same archived thinking prompt, greedy BF16 vLLM on A10, remaining 1,536-token allowance, populated MySQL fixtures. No training. Results on sqlgen-sft-data under sft/evaluations/grouped-kl-250978-trace-swap-54-v1/scored.json.

## Measured results

On 108 same-model replays, 105 reproduced the archived SQL exactly and 106 reproduced correctness. Exclude sources 18692 and 58175 for verdict changes. The stricter exact-SQL subset also excludes 17133.

| Trace donor | SQL generator | Correct on 38 stable losses | Correct on 14 reverse cases |
|---|---|---:|---:|
| SFT | SFT | 38 | 14 |
| SFT | Trained | 34 | 13 |
| Trained | SFT | 15 | 14 |
| Trained | Trained | 0 | 14 |

On 21 losses only the trace swap rescued the answer, on 13 either swap worked, on two only switching the decoder worked, and on two neither single change helped. Trace rescues by budget were 10/12 low, 13/14 medium and 11/12 high. In the exact-SQL subset the trained decoder recovered 33/37 with SFT traces. Across all 40 original losses it passed 35 with SFT traces and one with its own.

## Explanation

Changing only the supplied prefix frequently restored execution correctness. On source 37038, all conditions except trained trace plus trained decoder included the required year 2019. This illustrates an interaction between trace and decoder. Original reasoning was longer in 33/38 cases, with median length 68.5 versus 45 tokens.

## Limitations

Selection required a known outcome, so the diagonal scores are expected. Recovery is conditional on this failure set. The intervention changes wording, content and length together. Replay differences may reflect numerical sensitivity. Fixture agreement does not guarantee semantic equivalence.

## Next experiment

Compare trace pairs for missing conditions and grouping keys. On a small matched subset restore a missing constraint while controlling length, then recheck greedy execution with the trained decoder fixed.
