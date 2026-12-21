# Which SQL answers changed after 250K?

## Question

Where does the 140-answer net decline come from? Do the saved training advantages favor correct SQL?

## Prediction

The first examples suggested dropped filters and incorrect grouping. The reward might prefer less specific queries. These are exploratory hypotheses formed after seeing the overall decline.

## Controlled settings

Use the [original SFT benchmark and checkpoint paths](Screen250kTakeaways.md#original-sft-benchmark-follow-up).
[Pairing code](sql_pairs.py) checks identical IDs, contexts, budgets and reference SQL. Run
`python sql_pairs.py before.json after.json pairs.csv` with the two scored.json files and SQLGlot 30.31.0.
Compare outer clauses, ignoring output aliases. C means correct on fixtures, W means runnable with a wrong result and F means rejected or failed execution.

The [CPU MySQL audit](https://modal.com/apps/ansh251/main/ap-j83jCyzw571LXZs8TBw0sM) joined updates 1–25 from the pilot and 26–179 from the continuation to TRAIN source IDs. [Scoring code](reward_audit.py) uses the shared MySQL judge, with four saved draws per question and no resampling. Only SQL is included.

## Measured results

| Reference query | Cases | SFT correct | KL correct | Net |
|---|---:|---:|---:|---:|
| Outer GROUP BY | 1,108 | 700 (63.18%) | 599 (54.06%) | −101 |
| No outer GROUP BY | 1,953 | 1,169 (59.86%) | 1,130 (57.86%) | −39 |

The grouped decline was 63 low, 34 medium and 4 high. Within grouped questions, 134 C→W and 52 W→C give 82 net losses. Another 56 C→F and 37 F→C account for 19.

### All 512 runnable flips

Each pair appears once in this table. These categories describe edits between outputs. They do not assign blame to a single clause.

| Changed outer clauses | Lost | Gained | Net |
|---|---:|---:|---:|
| WHERE only | 136 | 102 | −34 |
| GROUP BY alone or with SELECT only | 60 | 26 | −34 |
| SELECT expressions only | 31 | 13 | −18 |
| HAVING only | 3 | 0 | −3 |
| ORDER BY only | 2 | 2 | 0 |
| LIMIT only | 1 | 2 | +1 |
| Other combinations | 87 | 47 | −40 |
| Total | 320 | 192 | −128 |

Looking across categories, 85 losses dropped an outer GROUP BY present in the reference. Of these, 51 changed only grouping and output expressions. In 71 the output changed from two fields to one containing an aggregate. Only two recoveries added grouping when present in the reference. Dropping grouping when absent in the reference fixed 20 cases and lost five.

- Lost, sft-sql:438. A donation count per state became one count across all states.
- Gained, sft-sql:380. A count per district became the requested total number of community court cases.

Among 840 reference-grouped cases runnable both times, 806 SFT outputs and 692 KL outputs grouped results. Among 1,544 other cases runnable both times, grouping fell from 73 to 31. The shift affects both required and unnecessary grouping.

### Training reward

Of 341 SQL prompts, 70 had four passing draws, 121 had none, and 150 had both. On mixed prompts, correct draws had higher mean advantage on 122, but an incorrect draw had the highest advantage on 38. Correct draws won 370 of 490 within-question comparisons against wrong draws. Among runnable wrong draws only, correct draws won 159 of 219 comparisons.

On 119 of 121 all-wrong prompts at least one failure had positive advantage. Another 86 mixed prompts gave positive advantage to a wrong answer. Of 720 positive draws, 360 failed execution correctness (247 from all-wrong groups and 113 from mixed groups). These are counts, not gradient magnitudes.

Update 56 asked for sum of revenue by genre. The correct grouped query received +0.716. Two identical global totals each received +0.150. A filtered wrong answer received −1.017. The correct answer ranked first while both global totals also received positive weight.

## Explanation

The model uses grouping less often. That fixes unnecessary breakdowns, but costs more when a breakdown is required. Group-relative scoring can reward a wrong answer that beats its peers. The evidence does not show a universal reward preference against grouping. Among reference-grouped TRAIN prompts, correct grouped answers beat wrong runnable ungrouped answers in 18 of 21 such draw pairs (GROUP BY text match).

## Limitations

Single run, correlated draws, finite fixtures and exploratory subgroup analysis. Different SQL can pass on the same fixture, including empty results. A changed clause may be incidental. The two checkpoints show the change but cannot locate its first update or establish its cause.

## Next experiment

Run the same greedy grouped and ungrouped cases on saved milestones, holding prompts and judge fixed. Track grouping omissions and unnecessary grouping separately. Then test one intervention at a time, starting with suppressing positive policy weights on all-wrong groups while retaining the same sampling budget.
