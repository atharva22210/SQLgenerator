# SQL execution and thinking budgets on 347 development questions

On the 347 completed held-out questions, zero-thinking produced more reference matches than the other requested budgets. This cost-limited partial panel is separate from the later paired Qwen-data experiment.

## Question

How often does changing the requested thinking budget change the correctness of a generated query for the same schema and question?

## Prediction

Longer thinking might fix errors in a direct answer. The earlier eight-question diagnostic showed switches in both directions.

## Controlled settings

| Setting | Value |
| --- | --- |
| Checkpoint | Same selected 8,192,034-token Muon screen checkpoint |
| Planned panel | 600 development questions, excluding the eight loss-monitoring questions |
| Completed panel | First 347 complete questions before the cost stop |
| Instructions | Four independent zero/low/medium/high generations per question |
| Decoding | Greedy; maximum 1,536 new tokens |
| Scoring | Same populated MySQL fixture per question; original thinking caps |

## Measured results

| Budget | Executed | Matched reference | Length adherent |
| --- | ---: | ---: | ---: |
| Zero | 249/347 | 112/347 | 330/347 |
| Low | 238/347 | 94/347 | 281/347 |
| Medium | 237/347 | 93/347 | 301/347 |
| High | 240/347 | 95/347 | 338/347 |

Zero and high both passed on 73 and both missed on 213. Zero alone passed on 39, and high alone passed on 22.

## Explanation

On the 39 regressions from zero to high, 25 high-budget queries executed with different results and 14 failed to run, including nine unknown-column errors. For example, a question requested total sightings for each animal. Both outputs grouped by animal and summed sightings. Only the direct answer also selected the animal column, as the reference required.

## Limitations

The user stopped generation to limit cost. These were the first 347 complete questions of a panel ordered by domain and complexity. The scoring excluded the two responses from the unfinished question. Each comparison uses a single populated fixture. This panel measures answerable SQL on SFT-held-out domains and does not measure grounded abstention.

## Next experiment

Evaluate the same checkpoint on 50 randomly sampled questions actually seen during SFT. Compare zero and high budgets and preserve paired transitions. Compare training mixtures later on common answerable, abstention and chat panels.

[Scoring run](https://modal.com/apps/ansh251/main/ap-b1WSkQOnv0ejDW7k1WU5P1). Scores are on the ansh251 sqlgen-sft-data volume at `sft/evaluations/muon-32k-wd0-grouped-dev600-v1/scores-partial.json`.
