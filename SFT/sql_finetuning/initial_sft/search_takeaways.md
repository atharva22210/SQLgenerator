# Choosing an SFT optimizer recipe on the earlier dataset

The lowest measured screening loss came from Muon, a 32,768-token batch target,
and zero hidden-matrix decay. This is a provisional choice from eight validation
examples and one seed, not proof that it maximizes SQL execution accuracy.

## Question

Which learning rate, optimizer, batch/LR recipe and decay setting should we use
for subsequent SFT? This search predates the regenerated Qwen reasoning targets.

## Prediction

No numerical prediction was preserved. The search first compared learning rates,
then batch/LR recipes, then decay. The direction of the measured differences is
reported below; no result has been reconstructed from a prediction.

## Controlled settings

| Setting | Value |
| --- | --- |
| Model | Same final pretrained 48.6M initializer; fresh optimizer per candidate |
| Data | Earlier tokenized SFT bundle; manifest SHA-256 `7330d96ce653387021650d3d901497c4329b6dd08477b1e43dae994838a458b3` |
| Sampling | 95% SQL / 5% abstention by example; 25% direct answers within SQL draws |
| Screening target | 8,192,000 additional non-padding input tokens |
| Actual common screening stop | 8,192,034 input tokens; whole rows are not truncated |
| LR schedule | 3% warmup, then cosine over a fixed 32,768,000-token horizon |
| Validation | Same eight low-budget SQL examples; assistant-token loss |
| Seed / compute | 42; one A10 per training candidate; sequential screens |

The 8.192M screen stops before the end of its LR schedule. It is different from
later Qwen-data runs whose complete cosine schedule ends at 8M. Muon's companion
AdamW peak is 0.0003 at the 16,384 batch baseline and scales by the same square-root
factor as the hidden-matrix LR in the batch comparison. Companion embedding decay
stays 0.01 and norm decay stays zero when hidden-matrix decay is removed.

## Measured results

The historical W&B histories were read back on December 17, 2026. Every candidate
below has a validation measurement at the same 8,192,034-token stop. Some runs
subsequently continued; their later values are not substituted into this table.

| Optimizer | Batch target | Peak LR | Primary decay | Updates | Validation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| AdamW | 16,384 | 2e-05 | 0.01 | 492 | 1.068090 |
| AdamW | 16,384 | 5e-05 | 0.01 | 492 | 0.865050 |
| AdamW | 16,384 | 0.0001 | 0.01 | 492 | 0.766974 |
| AdamW | 16,384 | 0.0003 | 0.01 | 492 | 0.669273 |
| Muon | 16,384 | 0.0003 | 0.01 | 492 | 0.857533 |
| Muon | 16,384 | 0.001 | 0.01 | 492 | 0.711520 |
| Muon | 16,384 | 0.003 | 0.01 | 492 | 0.650703 |
| AdamW | 8,192 | 0.00021213203 | 0.01 | 969 | 0.666031 |
| AdamW | 32,768 | 0.00042426407 | 0.01 | 248 | 0.685912 |
| Muon | 8,192 | 0.0021213203 | 0.01 | 969 | 0.665817 |
| Muon | 32,768 | 0.0042426407 | 0.01 | 248 | 0.648104 |
| AdamW | 32,768 | 0.00042426407 | 0 | 248 | 0.685569 |
| Muon | 32,768 | 0.0042426407 | 0 | 248 | 0.647562 |

## Explanation

At the 16,384 batch target, increasing AdamW's tested peak from 0.00002 to
0.0003 lowered validation loss from 1.068090 to 0.669273. Increasing Muon's
hidden-matrix peak from 0.0003 to 0.003 lowered it from 0.857533 to 0.650703.
The latter uses a companion AdamW peak of 0.0003.

The batch comparison changed batch size and LR together using square-root
scaling. It therefore compares recipes, not batch size in isolation. Among the
tested Muon recipes, the 32,768 target had the lowest measured loss. Removing
hidden-matrix decay changed that loss from 0.648104 to 0.647562. This small
difference has no repeated-seed uncertainty estimate.

The selected trajectory later reached 16,384,438 tokens
and validation loss 0.535825. That longer result is not an equal-budget
competitor in the screening table. Its generation comparison is recorded in
[the continuation report](token_budget_evaluation_takeaways.md).

## Limitations

One seed and eight reused validation examples make the ranking provisional.
Candidates were selected on token loss, not generated SQL execution. Earlier
run configs omitted decay; the 0.01 entries are explicitly recovered from the
historical function default. H1's final validation was logged during recovery.
The data and response caps differ from the later Qwen-data experiments.

## Next experiment

Check actual SQL and budget adherence using the selected checkpoint. Keep the
screening result separate from later target-regeneration and mixture changes.

## Sources and reproduction

[Measured settings and validation history](search_results.json),
[comparison CSV](search_results.csv), [training code](search.py),
[CPU-only evidence recovery](https://modal.com/apps/ansh251/main/ap-YC52JTVkY9gHav2afo0vs9).
Each JSON/CSV row retains its original W&B URL. Checkpoints remain under
`sft/runs/<run-name>/` on `ansh251/main/sqlgen-sft-data`; the selected run preserves
`step-248-screen.pt` separately from its continued `latest.pt`.

Historical search code is now imported as `SFT.sql_finetuning.initial_sft.search`.
Publishing these records did not rerun any candidate or claim a new winner.
