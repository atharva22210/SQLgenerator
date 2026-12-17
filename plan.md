# Day 2 — Full SFT, data efficiency and behavioral retention

> Historical proposal: completed SFT experiments and their measured results are indexed in [SFT/README.md](SFT/README.md). This proposal is not the current execution queue.

**Status:** proposed experiment plan for approval. Data preparation is complete;
this document does not launch training.

**Main question:** does a small, clean dataset teach response format and budget
control sooner than it teaches SQL capability? Alongside that comparison, find
a useful SFT learning rate, test chat mixing, and establish a sequential
specialization baseline for Day 3.

## 1. Decisions at a glance

| Decision | Proposed choice |
| --- | --- |
| Starting model | Final raw 48,564,432-parameter pretrained checkpoint |
| Meaning of “SQL” throughout this plan | **SQL-task stream: 95% answerable SQL + 5% abstention** |
| Mixture percentages | Probabilities of drawing examples, not token shares |
| Main LIMA-inspired comparison | 1K, 5K, 10K and full eligible question pools |
| Main comparison budget | Same useful input-token budget per run |
| Chat ablation | 85% SQL-task stream + 15% chat |
| Optimizer | AdamW; tune SFT LR independently of pretraining LR |
| Execution | Sequential runs on one Modal L4 |
| Core training jobs | Four LR candidates, three additional size runs, one chat run, two forgetting stages |

“SQL-only” below means no chat. It **still includes abstention**. Abstention
targets remain clarification requests; correct SQL answers stay in the normal
SQL dataset.

## 2. What is already ready on Modal

Workspace **`ansh251`**, environment **`main`**, Volume **`sqlgen-sft-data`**:

```text
/vol/sft/sft-prep-20261206-v1/tokenized/
  manifest.json
  verification.json
  sql/{train,val}/{zero,low,medium,high}/part-*.parquet
  abstention/{train,val}/{zero,low,medium}/part-*.parquet
  chat/{train,val,test}/part-*.parquet
```

The completed manifest has `ready: true`: **17 buckets, 79 shards**. Its SHA256 is
`7330d96ce653387021650d3d901497c4329b6dd08477b1e43dae994838a458b3`.

| Available tokenized data | Train rows | Validation rows | Reserved chat test rows |
| --- | ---: | ---: | ---: |
| Normal SQL, including SQL-only response variants | 79,508 | 9,073 | — |
| Abstention, three budgets per question | 9,000 | 900 | — |
| Chat, complete eligible conversations | 334,209 | 37,118 | 20,329 |

Rows count response variants, not independent questions. Normal SQL has **39,759
training questions**, of which **39,749 have a supplied reasoning trace**.
Abstention has **3,000 training questions**, each with zero/low/medium variants.

All saved IDs decode to the agreed messages. User text and role headers have
loss label `-100`; assistant bodies and each assistant EOS are supervised.
Labels are unshifted because the existing Transformer shifts them internally.
The pretrained 32,768-token tokenizer is unchanged; maximum observed sequence
length is **4,075**, within the 4,096-token context. Source identities, hashes and
split/group separation were independently verified.

System-containing chat conversations were excluded at the user's request,
without deleting their source context. Twelve additional chat conversations
with incomplete role order were excluded. No SQL or abstention rows were lost.

**Checkpoint prerequisite:** tokenization readiness does not establish model-file
transfer readiness. Before GPU training, finish/verify the destination raw
initializer and load it strictly with its saved architecture. The earlier model
transfer was incomplete; do not assume the weights are already in `ansh251`.

Expected initializer: `pretrained/final-1fa2fb849cc2/raw_init.pt`, 194,319,390 bytes,
SHA256 `a8b96836b205b6109de4759328df044360a54afc79360537a6517eea38375b59`.
Use the 15-layer, width-448 configuration, including `readout_base_width=512`.
Every independent run starts from these same raw weights, with a fresh optimizer
and schedule. Do not resume pretraining optimizer state or substitute EMA midway.

## 3. Sampling: include abstention without teaching blanket refusal

### Default mixture

| Recipe | Answerable SQL | Abstention | Chat |
| --- | ---: | ---: | ---: |
| SQL-task baseline and size sweep | 95% | 5% | 0% |
| Chat-mixed candidate | 80.75% | 4.25% | 15% |

The second row is exactly `85% × (95% answerable + 5% abstention) + 15% chat`.
Five percent is a conservative starting hypothesis, not a measured optimum.
Abstentions are short, so their supervised-token share will be lower than their
example share. Log both shares and judge the ratio using recall **and** false
refusals. A later targeted 90:10 ratio comparison is optional if recall is weak.

### Choose a question before choosing its response

For the controlled size sweep, use the **39,749 trace-bearing training questions**
as the common eligible universe. The ten SQL-only questions without supplied
traces remain in the saved dataset but are outside this comparison.

1. Draw an answerable question from the selected pool, cycling through shuffled
   source IDs rather than repeatedly favoring neighboring file rows.
2. With probability 25%, use its zero-thinking SQL response. Otherwise use its
   supplied reasoning response and original low/medium/high label.
3. Preserve approximately the same domain, difficulty and trace-bin proportions
   in every subset. The resulting quota mix follows those frozen proportions;
   it is not automatically 25% for every label.

A question has a SQL-only response and **one supplied reasoning trace**. It does
not have independently supplied low, medium and high traces. Do not fabricate
other reasoning variants to balance the experiment.

For abstention, draw an eligible anchor question and then choose zero/low/medium
uniformly. Keep its actual insufficient schema and varied clarification target.
Sample negative types at approximately the full pool's 63% different-domain,
33% same-domain and 4% incomplete-schema proportions, recording actual draws.

Only use abstention anchors whose corresponding answerable question belongs to
the selected question pool. This ensures the same question can be seen with
sufficient and insufficient context. Their positive responses stay in the
normal SQL stream, not the abstention files.

One of the 3,000 abstention anchors lacks a supplied normal SQL reasoning trace;
it remains saved but is outside this quota-controlled universe. The full eligible
abstention pool therefore has **2,999 anchors**.
Apply these selections as source-ID indices over the finalized tokenized files;
do not change their token IDs or retokenize the corpus for each subset.

### Budget meanings

- Zero: no thinking block.
- Normal SQL trace bins: low 1–400, medium 401–450, high 451–1,024 reasoning tokens.
- Requested generation limits: low ≤400, medium ≤450, high ≤1,024.
- Abstention uses requested ceilings; its medium explanations are not padded
  to 401 tokens. No high-thinking abstention training variant currently exists.

Score ceiling adherence separately from matching the source trace-length bin.
Evaluate high-budget abstention only as an explicitly unsupported/generalization
slice; do not imply that it was trained.

## 4. Freeze evaluation before tuning

Keep the existing SFT training domains/families separate from held-out data.
Create development and final evaluation indices within the current SQL validation
pool, without moving any records into training. Assign whole connected groups:
question variants, schema families, and abstention source/donor families stay
together. Use a deterministic approximately 50:50 development/final partition.
Keep official chat test reserved. “OOD” here means held out from SFT training
domains; it is not proof of absence from pretraining.

Use one fixed development panel throughout tuning, targeting about 600 answerable
SQL questions across domain and difficulty labels, the available development
abstention anchors with their normal-schema counterparts, and 200 chat
conversations. Freeze actual eligible counts and fixture hashes before training;
do not weaken grouping rules to hit a round number. Final evaluation stays
untouched until the selected recipes/checkpoints are fixed.

| Metric | Definition and interpretation |
| --- | --- |
| Structural adherence | Correct budget tag, complete optional thinking block, valid final response layout and termination |
| Budget adherence | Tokenize generated reasoning with the exact tokenizer; check the requested ceiling and zero-thinking rule |
| MySQL result accuracy | Generated result matches the reference on the same populated fixture |
| Execution success | Query ran; report separately because this does not establish correctness |
| OOD accuracy | Report result accuracy by easy/medium/hard and by held-out domain |
| Joint SQL success | Correct result **and** valid format **and** budget adherence |
| Abstention recall | Correct clarification on insufficient-context examples |
| False-refusal rate | Refusal on answerable questions, including the matching original-schema counterparts |
| Grounded clarification | Identifies the missing context, requests useful schema information, and emits no guessed SQL |
| Chat | Assistant-only validation loss/perplexity, fixed rubric and saved qualitative examples |
| Efficiency | Useful input tokens/s, supervised tokens/s, padded positions/s, GPU time and measured cost |

Proposed difficulty mapping: basic SQL → easy; aggregation/single join → medium;
multiple joins/subqueries/window functions/set operations → hard. Preserve the
original seven-label breakdown too; these labels are an evaluation convention.

Reuse the existing MySQL fixture/result-comparison approach in
[`judge.py`](pretraining_experiments/mysql_sft_pilot/judge.py), adapting its input
interface to this experiment. Compare duplicates and ordering correctly; record
error codes such as 1064/1054/1055. Report coverage and unsupported write tasks
separately: the existing judge is SELECT-only. Do not call its score accuracy
over every SQL command. Known single-fixture/NULL false positives need
discriminating fixtures and a small semantic review.

Use greedy decoding with fixed prompts, parser and generation limits. Evaluate
the same answerable questions at different requested budgets. During sweeps,
use zero and high on a smaller fixed panel; finalists get all four budgets and
the full frozen panels. Abstention's supported evaluation budgets are zero/low/
medium. Do not force-close or shorten thinking to make adherence appear better.
Use a 1,536-new-token limit for SQL/abstention and 1,024 for the fixed short-chat
panel; reserve that space within context when selecting evaluation prompts.
Generate until EOS or the limit, and extract final SQL after the thinking block.
The older generator's stop-at-SQL-tag behavior is not an EOS-adherence check.

## 5. Common training recipe

| Setting | Fixed value |
| --- | --- |
| Update method | Full parameter SFT |
| Optimizer | AdamW, betas (0.9, 0.999), weight decay 0.01 |
| Effective batch target | 16,384 useful, non-padding input tokens |
| Full-run budget `T` | 32,768,000 useful input tokens; nominally 2,000 updates |
| Schedule | 3% token-based warmup, then cosine to zero |
| Gradient clipping | Global norm 1.0 |
| Precision | BF16 on the GPU; reuse existing model memory optimizations |
| Initial comparison seed | 42; confirmation seed 43 where selected |
| Context and tokenizer | Fixed at 4,096 and the pretrained tokenizer |
| Loss | Mean over supervised assistant tokens, including thinking/final answer/EOS |

Keep complete examples. Accumulate toward the useful-token batch target and
record actual counts; the last batch can differ slightly rather than truncating
a response. Base schedule progress on actual tokens. Weight accumulated losses
by supervised-token counts, not an unweighted average of unequal microbatches.
Use the verified SFT labels through `training.sft_dataset`; do not flatten them
into the old pretraining token stream. Right-padding is a correct initial option;
any packing must preserve attention boundaries and the same loss masks.

Save loss/checkpoint information at common token milestones. Use cheap per-bucket
loss evaluation frequently and generation at roughly `T/4`, `T/2` and `T`.
Report final equal-budget performance plus separately labeled best-development
checkpoint results. Log actual question coverage, repetitions and effective
passes: a 1K pool is replayed far more often than the full pool.

## 6. Run order

### Phase A — Baseline and learning rate

**L0:** evaluate the unchanged pretrained checkpoint with the same zero-shot
message/inference format. A separately labeled three-shot reference is optional.

Run four full-budget AdamW candidates on the full eligible SQL-task stream:

| Run | Peak LR | Other settings |
| --- | ---: | --- |
| H1 | 0.00002 | Common recipe and 95:5 SQL-task mixture |
| H2 | 0.00005 | Same |
| H3 | 0.00010 | Same |
| H4 | 0.00030 | Same |

Choose `LR*` primarily from development joint SQL accuracy, with false-refusal
rate as a guardrail and abstention recall reported alongside it. A proposed
false-refusal target is ≤5%; it is an operational target, not a significance
claim. If all candidates fail it, record that failure and resolve it before
promoting a generalist checkpoint. Break close ties using lower false refusals
and measured cost. Never choose from final-test scores.

### Phase B — LIMA-inspired saturation curve: the main data experiment

[LIMA](https://arxiv.org/html/2305.11206v1) motivates testing whether format can be
taught with few examples while quality and diversity matter. It does not prove
that smaller datasets must beat larger clean datasets for our 48.56M model.

| Run | Distinct eligible answerable questions | Abstention | Training |
| --- | ---: | --- | --- |
| L0 | 0 | No SFT | Frozen pretrained baseline |
| L1 | 1,000 | Matching anchors only | `LR*`, common budget `T` |
| L2 | 5,000 | Matching anchors only | Same |
| L3 | 10,000 | Matching anchors only | Same |
| L4 | 39,749: full eligible pool | All 2,999 eligible anchors | Reuse the winning Phase A run |

Construct **nested** subsets with seed 42. Include a shared core of 50 matched
abstention anchors in every subset, approximately 32 different-domain, 16
same-domain and two incomplete-schema cases. Their answerable question IDs count
inside `N`, not as hidden extra training questions. Fill the remaining slots
using a deterministic ordering that tracks domain, difficulty and trace-bin
proportions. Report unavoidable deviations and unique schema-family counts.

For each subset, record the actual number of available matched abstention
anchors before launch. Their pool grows with `N`; their draw probability remains
5%. This tests the **combined SQL-task stream**, as requested. It does not isolate
answerable-data quantity from abstention-context diversity.

**Primary comparison:** same model, LR, batch, schedule, mixture and input-token
budget. Thus it measures available task coverage at equal compute, with small
pools replayed more often. **Secondary view:** plot format, budget adherence,
result accuracy and cost against processed tokens and effective passes. An
early peak followed by deterioration is evidence of overtraining under this
recipe, not proof that a small dataset cannot work.

**Prediction:** formatting may plateau before execution accuracy; larger pools
may keep improving medium/hard and held-out-domain SQL. These are unmeasured
predictions. We are not labeling the full source dataset “noisy.”

### Phase C — Chat mixture

Compare the full SQL-task baseline with one additional full-budget run at
**85% SQL-task + 15% chat**. Freeze 5,000 diverse eligible chat training
conversations, selected without validation/test access. Preserve complete turns.

This holds the answerable/abstention ratio within the task stream at 95:5. It
tests whether chat improves useful conversational behavior while preserving
SQL and appropriate refusal. Report the tradeoff instead of assuming zero SQL
loss. Prefer the chat mixture if chat improves and the joint SQL drop is within
a proposed two-percentage-point tolerance, with false refusals also acceptable.
That tolerance is a practical heuristic; show uncertainty and individual scores.

### Phase D — Sequential specialization and retention

Two stages start a separate branch from the same pretrained raw weights:

1. **Stage 1, `T/2`:** answerable SQL requests zero and low thinking, approximately
   equally, inside the 95:5 SQL-task stream. Save the checkpoint and evaluate
   every retained behavior.
2. **Stage 2, another `T/2`:** continue Stage 1 on high-thinking **answerable** SQL,
   keeping the 5% abstention background. Keep the chosen chat fraction unchanged
   between stages if the chat mixture is used.

Stage 2 starts from Stage 1 weights with a fresh AdamW optimizer and its own
`T/2` warmup/cosine schedule, rather than resuming Stage 1's finished zero LR.
Record this choice and use the same Stage 1 weights and token budget for Day 3.

Use the same fixed abstention anchors and zero/low/medium mixture in both stages;
choose anchors whose positive zero and high responses support both stages.
Evaluate zero/low SQL retention, high SQL learning, format, budget adherence,
false refusals and chat before/after Stage 2. Report absolute changes and the
original scores, not just a retention percentage with a tiny denominator.

**Do not assume collapse.** Content and available answerable budget both change,
so this is a sequential-specialization benchmark, not an isolated causal test of
reasoning length. Abstention/chat continue receiving rehearsal; preservation of
those behaviors does not prove they would survive without that rehearsal.
Keep the Stage 1 checkpoint for Day 3 mitigation comparisons.

## 7. Optional follow-ups, ordered by value

1. **Targeted curation at 5K:** compare L2 with 5K selected for schema/SQL/reasoning
   consistency and diversity. Match difficulty/domain/trace-length composition;
   keep the same matched abstention pool. Select all its positive counterpart
   IDs into both 5K pools. Do not compare “hard only” against a representative
   random pool and attribute the difference to cleanliness. Freeze curation
   rules first; automatic filtering alone is not exhaustive human verification.
2. **Close comparisons:** repeat the most important pair with seed 43. Report
   each seed, mean, sample standard deviation and paired item-level intervals.
   Two seeds are limited evidence. Give a close loser one neighboring LR
   (`0.5 × LR*` or `2 × LR*`) before claiming an intrinsic dataset disadvantage;
   keep the fixed-recipe result visible.
3. **Abstention ratio:** if the 5% recipe under-refuses, test a 90:10 task mixture
   with all else fixed. If false refusals rise, consider 98:2 instead. Do not tune
   ratios from final-test results or confuse training prevalence with deployment
   prevalence.
4. **Batch:** add 8,192 and 32,768 useful-token batches, reusing the 16,384 run.
   Hold `T` fixed; compare throughput and quality against actual processed tokens.
   One LR across batches is not evidence that each batch is optimally tuned.
5. **Muon bonus:** only after the AdamW baseline, consider SFT Muon peaks 0.001
   and 0.003, with the existing parameter partition and an explicitly specified
   companion AdamW LR. Do not copy the pretraining Muon LR or compare optimizer
   names at an assumed interchangeable LR scale.

These are extensions, not prerequisites for completing the core Day 2 result.

## 8. Tracking, cost and deliverables

Use new W&B runs, injecting `wandb-secret`. The copied configuration uses
`https://api.forge.coreweave.com`, entity `dkbsingh7-iit-delhi`; proposed project
`sqlgen-sft-day2`. Preserve this host when creating graph links. No credentials
belong in the plan, repository or run configuration.

Record model/tokenizer/data/subset hashes, source IDs, mixture draw probabilities,
actual token shares, seed, LR, optimizer state policy, padding/packing policy,
useful and supervised tokens, throughput, memory, checkpoints and generations.
Inspect actual W&B history/chart data in the first real run. There is no separate
smoke-training sweep in this plan.

Core accounting: **eight full-budget runs plus two half-budget stages** = `9T`,
or about **294.912M useful input tokens**, excluding baseline and generation
evaluation. The ten training jobs run sequentially; baseline evaluation is an
additional inference job. Reuse the full LR winner for L4.

Actual runtime and total cost are not yet measured. For illustration only:

| Assumed useful SFT throughput | Core training time, excluding evaluation |
| --- | ---: |
| 10,000 tokens/s | 8.19 hours |
| 20,000 tokens/s | 4.10 hours |
| 40,000 tokens/s | 2.05 hours |

A batch of 16,384 tokens is not a throughput measurement. At the currently listed
L4 rate of $0.000206/s, GPU compute is about $0.74/hour; CPU/RAM and evaluation
are additional. Do not promise the original sheet's ~$2.75 total. Measure the
first real run, then update the remaining-run estimate. Generate outputs on GPU
and run MySQL result judging separately on CPU. [Modal pricing](https://modal.com/pricing)

Before implementation/launch: verify the Modal initializer, freeze subset and
evaluation manifests, agree on the proposed selection tolerances, and keep the
final test sealed. This plan itself authorizes no experiment launch.

Deliver the run/subset manifests, W&B links, per-example predictions and scores,
the L1/L2/L3/L4 saturation plots, the chat comparison, the Stage 1→2 retention
table, the selected generalist checkpoint, and the Stage 1 checkpoint for Day 3.
Place implementation and results under `pretraining_experiments/sft_day2/`, with
analytical `takeaways.md` alongside the code. Record question, prediction,
controls, measured results, explanation, limitations and next experiment.

### Evidence and reusable code

- [Verified tokenization manifest](pretraining_experiments/sft_data_analysis/results/tokenization-manifest.json)
- [Persisted-file verification](pretraining_experiments/sft_data_analysis/results/tokenization-verification.json)
- [Tokenization job](https://modal.com/apps/ansh251/main/ap-TrAkDgsNQL3oxyDCYx9MyK)
- [Shared messages](pretraining_experiments/sft_data_analysis/messages.py)
- [Token encoder and inference prefixes](pretraining_experiments/sft_data_analysis/tokenize.py)
- [Model-compatible SFT loader and collator](training/sft_dataset.py)
- [Earlier MySQL pilot and fixture limitations](pretraining_experiments/mysql_sft_pilot/takeaways.md)
- [LIMA paper](https://arxiv.org/html/2305.11206v1)
