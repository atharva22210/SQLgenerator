# SFT data preparation and token-length audit

This milestone stores the finalized source choice in Modal workspace **ansh251**
and measures existing text with the final pretrained model's exact tokenizer.
It preserves supplied reasoning and excludes `sql_explanation` from encoded
inputs/targets. The user approved the 400/450/1,024 thresholds after the length
audit. The current SQL split is the **disjoint-domain holdout** created by
`domain_split.py`; `split.py` preserves the original grouped baseline. Older
audit reports retain their original proposal status and counts as history.

## Final training tokenization

Use the `tokenized/manifest.json` inside the bundle for final SFT input, once it
has `ready: true`. The older `analysis/sql/sql-tokenized.parquet` is a provisional
length audit and is not the training dataset for the agreed message format.

```text
/vol/sft/sft-prep-20261206-v1/tokenized/
  manifest.json
  progress.json
  sql/{train,val}/{zero,low,medium,high}/part-*.parquet
  abstention/{train,val}/{zero,low,medium}/part-*.parquet
  chat/{train,val,test}/part-*.parquet
```

Each saved row has `input_ids`, aligned `labels`, assistant spans, length counts
and source/split identities. IDs decode to `User:` / `Assistant:` messages with
the agreed budget and thinking format. User content and role headers have label
`-100`; assistant bodies and each assistant EOS are supervised. The model shifts
labels once, so preprocessing does not shift them. Zero has no thinking block.
The exact pretrained tokenizer is reused without changing its vocabulary.

Normal SQL uses its supplied reasoning and SQL; abstention ends in clarification
with no SQL answer. Chat retains complete user/assistant turns, with zero-budget
markers and no fabricated thoughts. At the user's choice, whole chat records
containing system messages are excluded, keeping their original raw files.
Over-context and malformed conversations are excluded whole, never truncated.

Run CPU preprocessing, with per-shard resume and no model training:

```sh
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m pretraining_experiments.sft_data_analysis.launch --tokenize
```

`training.sft_dataset.iter_examples` reads a checksum-bound bucket, and
`collate_examples` right-pads complete examples for the current Transformer.
Unpacked rows must not be blindly flattened into a pretraining token stream:
that would discard the supervision masks and allow attention across examples.
Use `tokenize.prompt_ids` for inference with the same BPE segment boundaries.
See [tokenization findings](tokenization_takeaways.md) for verification and counts.

The bundle is on Volume **sqlgen-sft-data**, environment **main**, at:

```text
/vol/sft/sft-prep-20261206-v1/
  source-manifest.json
  tokenizer/                    exact saved 32K tokenizer
  sources/gretel/                full original train and test Parquet
  sources/synthetic_reasoning/   full reasoning-enhanced train Parquet
  sources/smol-smoltalk/         four train shards and one test shard
  prepared/mysql-candidates.parquet
  provenance/                   source/join/execution audits
  analysis/sql/                 token IDs, statistics and checksums
  analysis/chat/                per-conversation lengths and statistics
  chat-source-manifest.json
  bundle-verification.json
  splits-v1/                    original grouped baseline; retained chat files
  splits-domain-v2/             current SQL split: disjoint domain labels
```

The SQL subset contains 45,000 tasks matching the previous MySQL-executed SFT
partition; 44,985 have added traces. This is historical execution provenance,
not newly executed SQL or a semantic-quality review. Raw sources remain intact,
including original explanations. The original test and RL fixtures are not
folded into the prepared SQL candidates.
The reasoning source has 64,550 rows in total; only its 44,985 matches to this
selected partition are used here. The remaining source rows are not labeled
MySQL-incompatible by this preparation step.

Source revisions:

| Source | Revision |
| --- | --- |
| [gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql/tree/740ab236e64503fba51be1101df7a1be83bf455d) | 740ab236e64503fba51be1101df7a1be83bf455d |
| [meowterspace45/synthetic_text_to_sql_reasoning](https://huggingface.co/datasets/meowterspace45/synthetic_text_to_sql_reasoning/tree/c4c4aa00587c7476e27316dd3f0c507747138240) | c4c4aa00587c7476e27316dd3f0c507747138240 |
| [HuggingFaceTB/smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk/tree/f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc) | f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc |

The dataset cards list Apache 2.0 for these sources. Retain their attribution
and source revisions when redistributing derived records.

## What is counted

`analyze.py` verifies tokenizer fingerprint
`05b8bb66ea18f8328e785424de06fd6653c9147a7dbe686a4dd1627e224e85a1`.
It decodes each supplied `reasoning_trace` JSON and joins its `reasoning_steps`
with newlines. It does not rewrite steps or substitute the short explanation.
Reasoning lengths count this content only, excluding tags, question, schema,
answer SQL and EOS. The audit itself assigns no tiers and truncates no trace;
the later split step labels examples using the approved thresholds.

Per-task token IDs include a provisional MySQL/schema/question/Assistant prompt,
a direct SQL target, and an optional reasoning-plus-SQL target. INSERT fixture
values are excluded from schema input. Targets include structural tags and EOS.
The context-fit check uses separately encoded prompt/target pieces and no budget
instruction yet. Recheck it after choosing the final SFT template and budgets.

`chat.py` downloads all pinned smol-smoltalk shards and tokenizes conversations
using provisional `Role:\ncontent` headers. It records full conversation and
assistant-content lengths separately, keeps official train/test separate, and
preserves complete source conversations. Final assistant masks and training
windows are not chosen in this audit. Chat token IDs are transient; raw messages
and measured lengths are saved. SQL content/target IDs are saved as Parquet.

## Run and inspect

Local tooling uses the project's Python 3.13 `.venv` with `uv sync --locked`.
The remote CPU environment uses Python 3.13.15 and the same lockfile, with the
model dependency group omitted. No training secret or GPU is needed.

Verify the destination before writing; the profile name is a local alias:

```sh
.venv/bin/modal profile list
.venv/bin/modal volume list --profile ansh251 --env main --json
```

The browser authorization command creates a separate profile without asking
for credentials in chat:

```sh
.venv/bin/modal token new --profile ansh251 --no-activate
```

SQL analysis can be reproduced from downloaded bundle inputs into a new output:

```sh
.venv/bin/python -m pretraining_experiments.sft_data_analysis.analyze \
  --source artifacts/sft_dataset_overlap/gretel-mysql-reasoning-candidates.parquet \
  --tokenizer artifacts/sft_tokenization/tokenizer \
  --output artifacts/sft_tokenization/sql-analysis-new
```

The remote preparation entry point verifies uploaded source checksums, downloads
the pinned chat data, and measures every conversation on four CPU cores:

```sh
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m pretraining_experiments.sft_data_analysis.launch
```

It prints a function-call ID and bundle path. Follow the associated Modal app
to observe progress. This original audit command starts no model training and
does not create the final split files.
See [takeaways](takeaways.md) for the measured SQL distribution and recommendation.
The small [SQL statistics report](results/sql-statistics.json) and
[proposed tier statistics](results/proposed-tier-statistics.json) are retained
alongside the code; the large source and token-ID files stay on the Volume.

## Current SQL split: disjoint domains

The user chose separate SQL domains in training and validation. With seed 42,
sort the 100 source `domain` labels by SHA256 of
`[42, "sql-heldout-domain", label]` and reserve the first ten for validation.
The other 90 labels are training domains. Selection uses no model results.
The low/medium/high thresholds remain 400/450/1,024.

Some schema families span several domains. All rows from the reserved domains
go to validation; training-domain rows whose families touch validation are
excluded from the new prepared files. They are not moved to validation, which
would introduce training-domain labels there. Raw sources and v1 stay intact.

This is a holdout of **exact SQL domain labels**. Related labels are not merged
into semantic topics. It does not establish that those subjects were absent
from pretraining or general chat. Complexity is not used to select domains;
its measured distribution is recorded for interpretation.

```sh
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m pretraining_experiments.sft_data_analysis.launch --domain-holdout \
  --output-name splits-domain-v2
```

The new output holds six SQL budget files, two optional SQL-only files, task
assignments including exclusion reasons, and a final manifest. Examples include
their original domain and complexity as analysis metadata. Chat examples and
their assignments retain the v1 split and are referenced rather than copied.

The v2 manifest's `files[logical_name]["path"]` is relative to the preparation
**bundle**, not the v2 directory. For example, SQL low training resolves to
`splits-domain-v2/sql/train/low.parquet`, whereas chat training resolves to
`splits-v1/smoltalk/train.parquet`. Consumers must use those recorded paths.
The input SQL files are checksum-verified; inherited chat references retain
their original hashes and their file sizes/row counts are checked.

See [domain split findings](takeaways.md#current-split-disjoint-sql-domains) and
the [v2 manifest](results/splits-domain-v2-manifest.json) for counts and labels.
The files remain example-level Parquet; no SFT training is submitted.

## Original split policy: splits-v1

There are **45,000 distinct SQL questions**, with **44,985 supplied traces** and
15 missing traces. Each positive trace appears exactly once in low (1–400),
medium (401–450), or high (451–1,024). These are not three responses per question.
The separate optional zero set has 45,000 paired SQL-only responses; adding it
would yield 89,985 SQL response variants, still only 45,000 distinct questions.
It is excluded from the main reasoning example counts and does not silently
change the intended training mixture.

Use **seed 42**, targeting **90% train / 10% validation** in each budget (SQL)
or source category (chat). Whole groups are assigned in deterministic hash order
when they move per-label counts closer to the validation target. Group integrity
takes priority over exact percentages. The manifest records actual counts.

For SQL, connected families share a normalized CREATE definition, lexical SQL
answer, or normalized question. DDL comparison ignores INSERT fixtures, comments,
case and column order. A question using tables A+B links the A and B families.
All responses to a task, including optional zero, inherit its assignment before
budget files are written. Arbitrarily renamed schemas and semantic paraphrases
are not exhaustively detected. This is an SFT holdout, not a claim that the data
was absent from pretraining.

For smol-smoltalk, keep published test reserved and derive validation only from
published train. Group by normalized first user message across sources and
assistant variants; reserve every published test prompt from train/validation.
Deduplicate exact complete conversations, keeping the first eligible occurrence.
For the 4,096-token model, exclude over-context conversations whole from the
prepared files rather than truncate them. Raw sources remain intact. Prepared
test is also context-filtered and deduplicated, while the raw published test
remains untouched. This is exact prompt grouping, not semantic deduplication.

The resulting example-level files are:

```text
splits-v1/
  sql/train/{low,medium,high}.parquet
  sql/val/{low,medium,high}.parquet
  sql/task-assignments.parquet
  sql_optional_zero/{train,val}.parquet
  smoltalk/{train,val,test}.parquet
  smoltalk/assignments.parquet
  manifest.json
```

SQL files contain question, CREATE schema, SQL, supplied reasoning, budget,
reasoning-content token count, family/split IDs and source provenance. Chat
files retain original messages, source and conversation-length measurements.
Assignment files include all source rows and record chat exclusion reasons.
No `sql_explanation` is included in the prepared model examples.

Run the CPU split step in the explicitly selected workspace:

```sh
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m pretraining_experiments.sft_data_analysis.launch --split --output-name splits-v1
```

The step checks source checksums and refuses to overwrite an existing output
directory. `manifest.json` is published last, after overlap checks and output
checksums. A directory without that manifest is incomplete. These are Parquet
example buckets, not packed training `.bin` files: final budget instructions,
chat formatting and assistant-only loss masks are still a separate milestone.
Recheck full context lengths under that final format before training.

Completed counts are in the [final manifest](results/splits-v1-manifest.json):
437,363 main training examples and 48,609 validation examples, plus 24,028
reserved prepared chat test conversations. The optional SQL-only files contain
40,487 train / 4,513 validation variants and are excluded from the main totals.
See [takeaways](takeaways.md#finalized-grouped-split) for each budget's counts,
exclusion reasons, overlap audits and the completed Modal job link.

## Readable examples in VS Code

Small previews of the current `splits-domain-v2` SQL files are saved locally:
[zero](examples/zero/examples.json), [low](examples/low/examples.json),
[medium](examples/medium/examples.json), [high](examples/high/examples.json).
Each file includes three train and three validation records with their original
question, schema, reasoning, SQL and provenance. `messages` shows the shared
`user`/`assistant` conversation format used by SQL and abstention examples.
The user requests a budget and supplies the schema/question. The assistant
echoes the budget, places reasoning inside `<think>`, and then gives the SQL
block. Zero has no thinking block. `content` is simply each role's message text.
It adds no `sql_explanation` or new reasoning. Normal training Parquets retain
their structured source columns; `messages.sql_messages` renders those columns
into this conversation format. Final tokenization above supplies assistant loss
labels; packing is optional and remains separate.

The same `messages.format_messages` function renders stored abstention messages.
For abstention, the text after `</think>` is a clarification request, without a
SQL block. The `reasoning` and `clarification` fields outside `messages` are
audit copies; do not append them to the assistant target a second time.

The source file paths and hashes are recorded in each JSON and verified before
preview creation. Remote copies are in `previews/sql/<budget>/examples.json`
under the existing bundle. See also the requested abstention previews:
[zero](../sft_abstention/examples/zero/examples.json),
[low](../sft_abstention/examples/low/examples.json),
[medium](../sft_abstention/examples/medium/examples.json).
