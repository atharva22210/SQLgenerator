# MySQL execution accuracy on the refreshed SQL validation split

The reasoning-only Qwen-data checkpoint matched 1,832 of 3,061 reference results
(59.85%). The high group was harder, but its questions also differed from the
low group. These group scores do not measure the effect of thinking longer.

## Question

How often does the 8M-token Muon checkpoint generate SQL that returns the dataset gold result?

## Prediction

The training loss suggested that the model had learned the target format. No numerical execution-accuracy prediction was recorded.

## Controlled settings

| Setting | Value |
| --- | --- |
| Model | Our 48.6M model after the reasoning-only Qwen-data 8M SFT run |
| Prompt groups | Low 1,343; medium 973; high 745 |
| Requested reasoning ceilings | Low 55; medium 79; high 512 student tokens |
| Decoding | Greedy batched Transformers; at most 1,536 new tokens |
| Correctness | Reference and predicted SQL results on the same populated MySQL fixture |

All 3,061 retained SQL validation prompts, one greedy generation per prompt, 1,536 new tokens maximum, dataset-populated fixtures, and a SELECT-only MySQL 8.4 user. The gold reference came from the original candidate matched by source ID. The engine used batched Transformers with KV caching after vLLM failed during its smoke test. The first four generated tokens matched native decoding on one prompt from each budget.

## Measured results

| Budget | Questions | Executed | Matched gold |
|---|---:|---:|---:|
| Low | 1,343 | 1,207 | 942 (70.14%) |
| Medium | 973 | 788 | 556 (57.14%) |
| High | 745 | 518 | 334 (44.83%) |
| Total | 3,061 | 2,513 | 1,832 (59.85%) |

Ignoring order on every fixture increases matches to 1,834. Both affected examples were low-budget. [Generation](https://modal.com/apps/ansh251/main/ap-w8s2TcolywwvlVNKGJYlMQ) · [Scoring](https://modal.com/apps/ansh251/main/ap-MwxJB7d1hanyv6oFAxiyy9)

## Explanation

548 responses failed to yield an executable accepted query. Another 681 executed but differed from gold. A single populated fixture can give coincidentally identical outputs for semantically different queries.

In the follow-up complexity audit, the median gold SQL length was 20, 28 and
35 tokens across the original low, medium and high groups. Joins appeared in
36/1,343, 135/973 and 147/745 gold queries. Reweighting low accuracy to the
high group's seven source complexity categories reduced it from 70.14% to
62.44%. High still scored 44.83%. Category composition accounted for some of
the gap, with question difficulty still varying within categories.

## Limitations

Each budget contains different questions. The split includes eight prompts used for loss monitoring. Hosted MySQL was unreachable, so scoring used the team's disposable MySQL 8.4 setup. No abstention examples were included.

## Next experiment

Ask the same questions with different budgets to separate question selection
from instruction effects. See the [paired comparison](../paired/takeaways.md).
Review executable mismatches for changed joins, filters and aggregations before
changing training settings.
