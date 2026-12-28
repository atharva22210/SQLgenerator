# WikiSQL identifier and schema diagnostic

## Question

Does a schema closer to the original SFT-1 presentation help the same checkpoint write executable WikiSQL queries?

## Prediction

Unmeasured before inference. Simpler identifiers and shorter schemas should improve parseability. Execution accuracy may improve less if the checkpoint still struggles to ground predicates and projections in the schema.

## Controlled settings

- Reuse the original 63 accepted examples in their saved order and retain the previous screening decisions. The starting greedy accuracy was 3/63 or 4.76%.
- Rename tables using their topics and normalize column headers to meaningful snake_case. Update explicit header phrases in 23 questions while preserving ordinary wording and data literals. Preserve INSERT values byte-for-byte, including empty strings, duplicate rows and NULLs. The original physical types and string collation stay in the MySQL fixtures.
- Render compact one-line CREATE TABLE statements for the model. Text-valued columns use TEXT in the prompt while native tables retain their original LONGTEXT definitions. Use the original SFT role encoder, tokenizer and checkpoint.
- Use one greedy completion and eight samples per prompt. Keep temperature 1, top-p 1, no top-k cap, a 1,536-token completion cap, and the same zero-thinking instruction and per-prompt seeds.
- Check every original and normalized reference in MySQL 8.4.13 before launching inference. Compare typed, duplicate-aware results and confirm each result against the saved WikiSQL reference output.
- Keep the experiment within 15 minutes. Selection and JEV decisions come from the pilot. Training stays idle.

## Measured results

All **63/63** original and renamed reference queries returned identical typed MySQL results. The matched panel's median schema length fell from **117 to 36 tokens** and median prompt length from **161 to 80 tokens**.

| Measure | Original schema | Normalized identifiers and compact schema |
| --- | ---: | ---: |
| Paired prompts with full rewards | 63 | 63 |
| Greedy SQL parseability | 30.16% | 79.37% |
| Sampled SQL parseability | 14.09% | 36.71% |
| Greedy accuracy | 3/63 (4.76%) | 5/63 (7.94%) |
| Pass@1 | 0.40% | 1.19% |
| Pass@4 | 1.59% | 3.85% |
| Pass@8 | 3.17% | 6.35% |
| Mixed-reward groups | 2/63 (3.17%) | 4/63 (6.35%) |
| All-correct groups | 0 | 0 |
| All-incorrect groups | 61 | 59 |

Each arm has 504 sampled completions and 63 independently decoded greedy completions. Three prompts went from greedy wrong to right. One went from greedy right to wrong. The original checkpoint's archived native greedy parity check passed. The diagnostic finished inside the 15-minute budget with the original JEV decisions. The offline suite ran 496 tests with one skip.

## Explanation

The parseability prediction held. Greedy completions that hit the token cap fell from 16 to 2. The count of greedy queries that executed rose from 6 to 31. Of those 31 executions, 26 returned an incorrect result. The formatting intervention improved query construction much more than it improved execution accuracy.

## Limitations

The diagnostic varies identifier names, prompt DDL formatting, and some question phrasing together. Its comparison measures the combined effect. The panel contains 63 previously accepted WikiSQL prompts. The eight samples characterize this checkpoint and decoding configuration on that panel.

## Next experiment

Greedy accuracy cleared the 5% floor by reaching 5/63. The net gain was two correct greedy queries and 59 groups still received zero reward on all eight samples. Hold WikiSQL expansion. Use the 26 executed wrong answers to distinguish column selection, filtering, and aggregation errors before choosing another dataset or an intervention.

## Reproduction

Stage the normalized fixtures with `python -m RL.external_source_profile.wikisql_diagnostic.rename ORIGINAL_PANEL INPUT_BUNDLE`, using the original pilot panel and fixture bundle. Then run `modal run --profile rl-exp --env main -m RL.external_source_profile.wikisql_diagnostic.run --deadline DEADLINE_EPOCH`. Artifacts are under `sqlgen-sft-data:/rl_experiments/external-source-profile-20261229-v1/wikisql-compact-schema/`. [Modal run](https://modal.com/apps/rl-exp/main/ap-DAZRCKhexmladHb4c7gGKR)
