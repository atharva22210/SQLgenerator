# Generated SQL and thinking-budget adherence after the optimizer screen

This eight-question check found that correct formatting and low token loss did not guarantee correct SQL. The same questions had been used to monitor loss, so this is a diagnostic rather than an independent final evaluation.

## Question

How often does the lowest-loss screening checkpoint generate the reference
MySQL result and respect the requested thinking budget?

## Prediction

No quantitative prediction was recorded before decoding.

## Controlled settings

| Setting | Value |
| --- | --- |
| Checkpoint | Selected Muon, 32,768-token batch target, zero hidden decay |
| Exposure | 8,192,034 input tokens; update 248 |
| Questions | Same eight low-SQL questions used in loss monitoring |
| Instructions | Zero, low, medium, high for every question; 32 outputs |
| Generation | Greedy BF16 on A10; maximum 1,536 new tokens |
| Thinking caps | Original zero 0, low 400, medium 450, high 1,024 |
| Correctness | Predicted and reference query on the same populated MySQL fixture |

## Measured results

| Requested budget | Result matches | Length adherent | Thinking tokens (min–max) |
| --- | ---: | ---: | ---: |
| Zero | 4/8 | 8/8 | 0 |
| Low | 2/8 | 6/8 | 321–409 |
| Medium | 3/8 | 8/8 | 331–433 |
| High | 4/8 | 8/8 | 394–503 |

Of 32 responses, 22 ran successfully, 13 matched the reference result, and 30
respected the length rule. All terminated with EOS. Both low-budget misses
contained 409 thinking tokens against the 400-token ceiling.

## Explanation

Length control was more reliable than SQL correctness on this panel. Nine
queries ran but returned a different result. Higher ceilings allowed longer
responses without consistently improving accuracy across the four budgets.

## Limitations

These are eight distinct questions reused in checkpoint selection. Their
32 responses are paired observations. Four matches had empty or entirely NULL
reference outputs, which provide limited evidence of semantic correctness.

## Next experiment

Repeat on the larger frozen development panel, stratified by SQL difficulty
and domain, and use discriminating fixtures to investigate ambiguous matches.

Per-example generations, panel, and scores are on ansh251/main volume
sqlgen-sft-data under `sft/evaluations/muon-32k-wd0-low-dev8/`.
[Evaluation run](https://modal.com/apps/ansh251/main/ap-xwuDvDpEhWKnp6WVJ6DFok) ·
[Checkpoint training run](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sql-finetuning/runs/ejcll7a9)
