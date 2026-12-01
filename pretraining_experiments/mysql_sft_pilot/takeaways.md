# MySQL supervised fine-tuning pilot

## Question and prediction

Can the 35M SQL generator learn to answer questions on schemas held out of SFT? The first check asks whether answer-only supervision can teach 32 simple training examples. The second starts again from the original pretrained weights and measures transfer from 2,000 examples. We expected memorization to be easier than transfer, particularly on joins and nested queries.

The [pre-SFT checkpoint comparison](mixture_25_vs_40/takeaways.md) records how the 25% and 40% mixtures performed before this pilot.

## Controlled settings

Both branches start from the final 40% SQL-document-mixture checkpoint at `/vol/checkpoints/pretraining_experiments/data_mixture/sweep-e8543a457099/sql-doc-40/latest.pt` on Modal volume `sqlgen-data`. Each uses the checkpoint's BPE tokenizer, a fresh AdamW optimizer, learning rate 0.0002, zero weight decay, batch size eight and gradient clipping at 1. The debug branch sees 32 examples for 40 epochs. The full branch sees 2,000 examples for two epochs. The loss covers SQL, the closing tag and EOS. Prompts contain the schema and question. Generation is greedy with a limit of 160 new tokens.

Seed 419 selects from the raw 45K MySQL SFT parquet. Eligible rows have inserts and a nonempty reference result at ingestion. Each canonical schema appears once across the three splits. The 56 development questions include eight per source difficulty label. Weighted accuracy uses each label's frequency among the eligible distinct schemas. The official 500-example test and the RL parquet are outside this pilot. The 32 debug references received a question-to-SQL review. The full training split includes harder examples across all seven categories.

The judge executes reference and generated SELECTs against the same populated MySQL fixture. It compares positional values, preserving duplicates, and checks row order when the reference has an outer ORDER BY. It scores an invalid or incomplete query as a miss unless the generated SQL itself executes and matches. Closing the tag is measured separately.

## Reproducing the comparison

From the repository root, build the panel from the raw SFT parquet. Use a fresh directory and run group for a new experiment. Run the baseline, debug and full stages in that order, scoring each stage after its generations are saved.

```sh
mkdir -p artifacts/mysql_sft_pilot
.venv/bin/python -m pretraining_experiments.mysql_sft_pilot.panel \
  /path/to/sft_train_45k.parquet artifacts/mysql_sft_pilot/final-panel.json
stage=baseline
pilot_dir=artifacts/mysql_sft_pilot
.venv/bin/modal run -m pretraining_experiments.mysql_sft_pilot.run::main \
  --panel "$pilot_dir/final-panel.json" --name "$stage" \
  --output "$pilot_dir/$stage.json" --run-id YOUR_NEW_GROUP
.venv/bin/python -m pretraining_experiments.mysql_sft_pilot.judge \
  "$pilot_dir/final-panel.json" "$pilot_dir/$stage.json" "$pilot_dir/$stage-scored.json"
.venv/bin/python -m pretraining_experiments.mysql_sft_pilot.report "$pilot_dir"
```

The judge uses the existing local MySQL connection configuration. It creates a unique scratch database per worker, uses the evaluation account for predictions and removes its fixtures at the end. Training checkpoints are under `/vol/checkpoints/mysql_sft_pilot/mysql40-p419/`. Each saved file includes model weights and configuration for further evaluation.

## Measured results

| Evaluation | MySQL result match | Executed | Emitted closing tag |
|---|---:|---:|---:|
| Pretrained, 32 debug questions | 0/32 | 0/32 | 1/32 |
| Debug SFT, same training questions | 32/32 | 32/32 | 32/32 |
| Pretrained, 56 held-out questions | 0/56 | 0/56 | 4/56 |
| Full SFT, same held-out questions | 8/56 | 24/56 | 37/56 |

The development score rose from 0% to 14.3% unweighted and 14.4% weighted by difficulty frequencies across 29,054 eligible schemas. Matches by source label were basic 1, aggregation 1, single join 2, multiple joins 1, subqueries 1, window functions 2 and set operations 0, each out of eight. A label describes the dataset reference. A match in a join category can occur even if the generated SQL omits the join.

All 32 debug answers reproduced their reference text after whitespace trimming. W&B recorded debug answer loss from 2.433 to 0.00089 over 160 updates and full-run answer loss from 2.635 to 0.821 over 500 updates. These are first and last logged minibatches. [Baseline](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/SQLGen-MySQL-SFT-Pilot/runs/8r55v5r0) · [Debug](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/SQLGen-MySQL-SFT-Pilot/runs/urrra6jj) · [Full](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/SQLGen-MySQL-SFT-Pilot/runs/es06ds3f)

## Explanation and limitations

Reviewing all eight execution matches found two with clearly equivalent logic (source rows 10650 and 35318), one plausible answer with different output granularity (38737), and five whose logic misses part of the question (2782, 25807, 30182, 47779 and 55612). Three of the five returned NULL on both sides. For example, row 55612 counted every company in each country even though the question specified fair labor practices. Execution on that fixture could not distinguish the queries. The paired prompts, outputs, verdicts and reviews are in [heldout_predictions.jsonl](heldout_predictions.jsonl).

The model learned the output format and some simple SQL on schemas held out of SFT. The panel measures one seed, one model and a small synthetic dataset. Pretraining overlap was not audited. We have not estimated semantic accuracy over the full data distribution or measured how the 135M model would perform.

## Next experiment

Keep this panel for paired comparisons. Add discriminating fixtures to the five known false positives before using execution accuracy to select another checkpoint. For example, add a company without qualifying labor practices in a country that already has a qualifying company. The correct count stays fixed while a query that counts all companies changes. Keep the official test reserved.
