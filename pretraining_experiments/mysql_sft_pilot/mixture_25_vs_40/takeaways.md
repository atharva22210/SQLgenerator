# Held-out text-to-SQL generation at two SQL mixtures

## Question and prediction

Does either final pretraining checkpoint answer more held-out SQL questions? The 40% checkpoint had lower teacher-forced SQL loss. Whether this improved whole-answer correctness was open before generation.

## Controlled settings

Both raw checkpoints came from data-mixture suite `sweep-e8543a457099`, update 1,000. The [shared evaluator](../../sql_generation_eval/README.md) selected the same 60 eligible validation documents at seed 12345. The corpus, manifest, prompts, and references matched across checkpoints. Decoding was greedy with a 256-new-token limit. All prompts stayed in the denominator.

## Measured results

| SQL document probability | Correct | Incorrect | Uncertain | Emitted closing tag | Reached token limit | Prepared in SQLite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | 0 | 60 | 0 | 4 | 56 | 1 |
| 40% | 0 | 60 | 0 | 24 | 36 | 0 |

Candidate identities were shuffled within each pair before review. SQLite EXPLAIN checked whether each candidate could be prepared against its prompt's CREATE TABLE definitions. All 60 references prepared. Across checkpoints 119 of 120 candidates failed preparation. On document 54253 the remaining candidate prepared but grouped usernames and counted users. The question requested the location with the most accesses. No populated database or result-set comparison was used. See [paired verdicts](verdicts.csv), [25% generations](sql-doc-25.jsonl), and [40% generations](sql-doc-40.jsonl).

## Explanation and limitations

40% more often emitted an answer terminator. Neither model produced a correct whole answer on this panel. There were zero discordant correctness pairs. Missing columns, missing tables, and unfinished expressions prevented meaningful answers. The saved tokenizer gave a median reference length of 144 tokens; nine reference queries exceeded 256 tokens even before the closing tag. Equivalent answers can be shorter. These results apply to this pre-SFT generation setting and do not establish equivalence on the wider task.

## Next experiment

To choose a pretraining initialization for SFT, compare the checkpoints after identical SFT on the same training data, then score both on a separate untouched execution-backed panel with enough answer space.
