# Balanced on-policy SQL distillation

## Question and prediction

Can a small, varied SQL practice pool improve the original SFT-1 model's
performance on hard Shop SQL while preserving accuracy on familiar
single-table problems? The previous pilot used single-table practice and
saw lower held-out Gretel accuracy. This pilot adds SQL skills that can
transfer across business domains and keeps a fixed share of ordinary
single-table practice. The prediction is a better chance of recovering
all-wrong Shop groups with less change to Gretel accuracy. This is unmeasured
until the post-training execution comparison.

## Pool and checks

| Role | Questions | Purpose |
| --- | ---: | --- |
| Synthetic updates | 96 | Twelve SQL families across eight business domains |
| Ordinary replay | 96 | Previously JEV- and MySQL-verified Gretel reserve, from distinct schemas |
| Teacher comparison | 24 | Synthetic questions from two business domains outside synthetic training |
| Retention checkpoint comparison | 32 | Separate, archived Gretel reserve questions |

The SQL families cover column selection, simple status filtering, date
windows, conjunctions, distinct counts after joins, joined aggregation,
single-table and joined grouping, ordered top-N with an explicit tie
breaker, correlated exclusion, HAVING, and NULL handling. Each business
domain exercises all twelve families. The standard four budget thresholds
are 0, 55, 79, and 512 reasoning tokens, with the original model's response
caps. Both update sources use all four budgets.

Each synthetic reference and a targeted executable mutation were tested
with independently generated data on two fixtures. Python computes
expected results directly from the populated rows. SQLite checks the
reference and mutation locally. The live verifier requires the reference
to match the Python result and the mutation to execute and return a
different result in native MySQL. The alternate fixture is for data
validation only.

Historical archived judgments validate the familiar replay examples.
The full pool is disjoint from the 1,481 frozen RL training and 250 RL
validation records and was also checked against the staged Shop SQL queue.
Checks cover example IDs, normalized questions, literal-masked question
and SQL templates, and prompt tokens under all four budgets. The live
audit also checks database, fixture, and schema identities. The exclusion
manifest is `distill-only-denylist.jsonl` here and on the private
`sqlgen-sft-data` volume under
`/sft/distill_only/sft1-balanced-opd-v2/distill-only-denylist.jsonl`.

## Controlled settings

The student and frozen teacher start at the checksum-verified original
SFT-1 checkpoint. The teacher comparison conditions on the student's
actual answer prefix through the opening SQL tag, preserving any reasoning
the student wrote. Compare the ordinary continuation to the verified
assistant demonstration and a verified SQL plan with its query. All three
arms use the same prefixes and seeds, with four continuations each.

The bounded run permits twelve optimizer updates on one Modal A10, one
pass through the training pool, eight synthetic questions and eight
ordinary replay questions per update, and AdamW at 1e-5. The target
distillation loss acts on SQL continuation positions. On replay questions,
the teacher and student see the same ordinary prompt and the teacher
supplies original SFT-1 probabilities on the student's response tokens.
When a synthetic response has no usable SQL continuation, its loss uses
the original SFT-1 probabilities on the ordinary prompt instead.

The separate 32-question Gretel retention set selects the latest checkpoint
within three percentage points of original SFT-1 pass@1, using matched
seeds and eight rollouts at updates 4, 8 and 12. The check is a bounded
pilot screen. The final RL comparison includes 48 historically hard Shop
SQL question–budget pairs, 24 held-out Shop SQL questions and 40 held-out
Gretel questions under all four budgets. Those RL prompts are used only
for evaluation. No GRPO is part of this experiment.

A separate three-word-shingle audit used the repository's 0.80 Jaccard
threshold, on raw and literal-masked questions. It flagged one archived
replay question against frozen RL training. The first launch was stopped
before any updates, the row was quarantined, and the rebuilt pool had no
hits against all 2,646 protected rows. The evidence is on the private volume at
`/sft/distill_only/sft1-balanced-opd-v3/near-duplicate-audit.json`.

## Reproduction and saved artifacts

Use the locked repository environment and a Modal profile for the
workspace that owns `sqlgen-sft-data`. The original study ran against
commit `5262d9c`, using the existing MySQL and vLLM images. Git contains
the experiment code and this report. The data, checkpoints, and raw
rollouts live on the private volume.

```sh
modal volume get --env main sqlgen-sft-data \
  /sft/distill_only/sft1-balanced-opd-v3/experiment.json \
  /tmp/sqlgen-balanced-opd-experiment.json

modal volume get --env main sqlgen-sft-data \
  /sft/runs/sft1-balanced-opd-v3/val100-v1/manifest.json \
  /tmp/sqlgen-balanced-val100.json

modal run --env main -m RL.balanced_opd.val100
```

The validation runner verifies the manifest against frozen RL data and
reuses the completed paired result when the manifest matches. To rebuild
the distillation payload, run `python -m RL.balanced_opd.build --help`
and supply the screened reserve payload, frozen train and validation
JSONL, protected staged Shop rows, and original tokenizer. The distillation
entry point is `RL.balanced_opd.run` and uses the archived payload above.
Use a separate experiment directory to develop a new training variant.

[Superseded launch](https://modal.com/apps/rl-exp/main/ap-nhvyt3rN4VfxEaxiMzcMkk)

[Corrected pilot](https://modal.com/apps/rl-exp/main/ap-bgJSpqlrxjTLOdrn2KriZO)

The corrected live audit checked 1,731 frozen RL examples, all 128
archived replay and retention references, and all 240 synthetic fixture
references. All 240 deliberately wrong queries executed and were rejected
by their result comparison.

## First teacher continuation check

On 24 failed student prefixes, the plain teacher continuation solved one
group in four draws. Both the demonstrated answer and the plan solved two
groups. Each of the three arms returned 2/96 correct completions, so there
was no measured pass@1 improvement. This run ended before any update.
The saved outputs are in `initial-prefix-results/`.

Manual inspection showed invented column names and filter values in some
student reasoning prefixes before the SQL tag. Both teacher contexts
frequently followed those incorrect premises. The follow-up reuses the
same student prefixes and native verifier. It replaces the teacher-only
reasoning prefix with a checked plan and compares full-schema and scoped-
schema versions. The frozen teacher can use the verified prefix at SQL
token positions. The learner still predicts the exact same on-policy
student SQL tokens, and the replay and retention controls are unchanged.

[Verified-reasoning retry](https://modal.com/apps/rl-exp/main/ap-WsRxcZYB0kdrWnBuNGmPHL)

The follow-up held the student examples and seeds fixed and improved
continuation accuracy. On 24 failed prefixes, plain SFT-1 scored 2/96
correct completions and solved one group in four attempts. Verified
reasoning with the full schema scored 16/96 and solved eight groups.
Verified reasoning with the schema scoped to the reference columns
scored 19/96 and solved eight groups. The scoped teacher was selected.
Both variants recovered seven groups, and neither lost the one solved
by the plain prefix condition. These are teacher measurements on
synthetic development questions.

The training loss aligns responses by SQL token position. For synthetic
practice, the teacher uses its verified plan followed by the student's
sampled SQL prefix. The student uses its own reasoning followed by the
same sampled SQL prefix. The ordinary replay questions keep the frozen
original model and student on the same prompt. Only the student weights
receive gradients.

## Retention screen

| Checkpoint | Pass@1 on the separate 32-question Gretel retention set | Pass@4 | Solved in eight |
| --- | ---: | ---: | ---: |
| Original SFT-1 | 46.09% | 77.23% | 27 |
| Step 4 | 44.53% | 73.08% | 26 |
| Step 8 | 44.92% | 73.30% | 26 |
| Step 12 | 42.97% | 69.06% | 25 |

Step 8 was the latest candidate within the preset 3-percentage-point
pass@1 margin. Step 12 crossed the margin. Checkpoint selection used
the retention reserve, independently of the frozen RL evaluation.
The selected teacher's 19 correct continuation samples came from simple
filters, combined filters, grouping, and HAVING. The development check
did not verify a correct join continuation, even though the update pool
included joins. Interpret any broad join improvement separately.

## Final transfer measurement

One seed, eight temperature-1 rollouts per question and budget. Each row
uses groups fully scored under both original SFT-1 and step 8. One hard
Shop group and one held-out Shop group could not be scored in a pair.

| Frozen evaluation panel | Paired groups | Pass@1 | Pass@4 | Pass@8 | Mixed groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historically hard Shop SQL | 47 | 1.33% → 1.60% | 4.10% → 4.22% | 6.38% → 6.38% | 3 → 3 |
| Held-out Shop SQL | 95 | 9.08% → 11.71% | 18.72% → 21.62% | 24.21% → 26.32% | 21 → 22 |
| Held-out Gretel | 160 | 31.33% → 32.73% | 52.44% → 55.13% | 62.50% → 64.38% | 88 → 94 |
| Both held-out sources | 255 | 23.04% → 24.90% | 39.88% → 42.65% | 48.24% → 50.20% | 109 → 116 |

Hard Shop SQL parseability rose from 71.01% to 81.91%. One hard group
became solvable and one went from solvable to all wrong, so 44 of 47
groups were all wrong at each checkpoint. Held-out Shop gained eight
solvable groups and lost six. Held-out Gretel gained ten and lost seven.
Measured truncation stayed below one percent on all three panels.

The original and candidate used the same frozen evaluation prompts,
sampling controls and MySQL verifier. The selected checkpoint is
`/vol/sft/runs/sft1-balanced-opd-v3/step-08.pt` on the private Modal volume.
The pilot completed twelve updates and saved steps 4, 8, and 12.
Peak PyTorch allocation in the measured update and evaluation phase was
2.91 GiB. The unchanged exclusion manifest was published under
`/sft/distill_only/sft1-balanced-opd-v2/distill-only-denylist.jsonl`.
The payload SHA-256 is
`aec6ab4db6aa01e67246a2f7af7710a20daad9011bda3cb91fb0ea1c4ae58034`.

## Explanation and limitations

The predicted improvement in held-out Shop with better Gretel retention
appeared in the paired sample. The predicted increase in hard Shop reward
signal did not appear. More parseable SQL made it to the verifier on
that slice, while the number of correct-query groups stayed flat. The
teacher's demonstrated strength in filters and grouping is consistent
with the broader gains, though the experiment changes data composition,
teacher context, loss positions, and learning rate together relative
to the prior pilot. It cannot attribute the gain to any one of those changes.

An exploratory bootstrap over held-out question clusters gives an interval
of approximately −1.17 to +5.22 percentage points for combined pass@1
change. This represents sampling variation within one evaluation and does
not measure variation across training seeds. Treat step 8 as a candidate
for a broader comparison. Use recovery on the all-wrong Shop cohort and
Gretel performance across the full frozen validation before committing a
GRPO run. The paired logs, teacher checks and update history are under
`/sft/runs/sft1-balanced-opd-v3/` on the private volume.

## Separate 100-question GRPO validation check

A seed-fixed draw selected 100 distinct questions across the frozen GRPO
validation set, with 50 Shop SQL and 50 Gretel, and 25 under each original
thinking budget. Each question used only one budget. The sample includes
26 questions from the earlier transfer panels. Both checkpoints used
identical prompts and seeds, with eight temperature-1 rollouts per
question and native MySQL scoring. All groups were fully scored.

| Panel | Pass@1 | Pass@4 | Pass@8 | Mixed groups |
| --- | ---: | ---: | ---: | ---: |
| Balanced sample | 19.75% → 24.00% | 35.31% → 41.56% | 41% → 48% | 36 → 45 |
| Shop SQL | 4.25% → 8.00% | 11.40% → 17.97% | 14% → 22% | 7 → 11 |
| Gretel | 35.25% → 40.00% | 59.23% → 65.14% | 68% → 74% | 29 → 34 |

Eight baseline all-wrong groups became solvable and one previously
solvable group became all wrong. Group parseability measured over the
rollouts rose from 78.38% to 87.38%. The overall result is source-balanced.
The exact sample, per-budget results, and paired rollouts are in
`/sft/runs/sft1-balanced-opd-v3/val100-v1/` on the private volume. No training was performed during this check.

[100-question validation run](https://modal.com/apps/rl-exp/main/ap-WlXIHYFsIfVWJxYPGExORw)
