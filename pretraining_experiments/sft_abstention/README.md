# Schema-grounded SQL abstention data

This auxiliary SFT dataset teaches the assistant to request missing schema
information when the retrieved context cannot support an explicitly requested
table. This bucket contains only insufficient-context examples. Answerable
examples remain in the regular SQL corpus. It adds no vocabulary tokens.
Thinking responses are synthetic explanations of the visible schema checks,
with varied clarification wording; they are not copied from the source SQL traces.

On Modal workspace **ansh251**, environment **main**, Volume **sqlgen-sft-data**:

```text
/vol/sft/sft-prep-20261206-v1/abstention-v1/
  train.parquet
  val.parquet
  train/{zero,low,medium}.parquet
  val/{zero,low,medium}.parquet
  examples/{zero,low,medium}/examples.json
  manifest.json
  examples.json
```

`/vol` is the Volume mount. Train has **3,000 questions / 9,000 response variants**
and validation has **300 questions / 900 variants**. Each question has zero, low
and medium responses, all with the same insufficient schema and assignment.
There are **zero answerable controls**. No new dataset version directory was
created; the existing paths are updated in place with a historical backup.

## Thinking budgets and readable examples

| Requested budget | Reasoning ceiling | Actual train tokens | Actual validation tokens |
| --- | ---: | ---: | ---: |
| zero | 0 | 0 | 0 |
| low | 400 | 27–65 | 29–66 |
| medium | 450 | 98–209 | 98–174 |

These are requested **ceilings**, not the normal SQL dataset's measured length
bins. Medium abstentions add visible columns and explain why assuming a table
mapping is unsupported. They are not padded to 401 tokens. Original SQL bins
remain low 1–400, medium 401–450, high 451–1,024.

The user message requests a budget, followed by the supplied schema and question.
The assistant starts with `<budget>zero|low|medium</budget>`. Low and medium then
contain `<think>...</think>`, followed by a varied clarification request. Zero
has no thinking block. No system message, SQL answer or `sql_explanation` is added.
Eight clarification patterns and independent explanation choices are selected
deterministically from the source ID; concrete tables and visible columns vary
with the context. This is template variation, not independent human review.

Open these local JSON files in VS Code:

- Abstention: [zero](examples/zero/examples.json), [low](examples/low/examples.json),
  [medium](examples/medium/examples.json).
- Normal SQL: [zero](../sft_data_analysis/examples/zero/examples.json),
  [low](../sft_data_analysis/examples/low/examples.json),
  [medium](../sft_data_analysis/examples/medium/examples.json),
  [high](../sft_data_analysis/examples/high/examples.json).

Each file includes training and validation examples. Normal SQL previews retain
the source records and add `messages` showing the shared role/content format:
the user requests a budget and supplies schema/question; the assistant gives
thinking followed by SQL. Normal training Parquets retain their structured
columns, which the shared formatter converts into messages.
Abstention previews are exact stored records, including actual messages and counts.

`content` is the text of that role's message, not an additional answer field.
For low/medium abstention, assistant content includes both the explanation
inside `<think>` and the final clarification after `</think>`. Only the latter
is the final answer; no SQL answer is included. The separate `reasoning` and
`clarification` fields are audit copies of those parts, not extra training text.

## Construction and label checks

Start with the retained tasks in `splits-domain-v2`. Source questions, source
schemas and donor schemas inherit that split before augmentation. Train/val
therefore retain disjoint domain labels, families and question/source IDs.

Accept an anchor only when its question explicitly names a physical table also
referenced by its source SQL. Recognized forms include `orders table`, `table
orders`, quoted names and literal underscore identifiers. Generic wording such
as "How many customers?" alone is excluded: a differently named people/accounts
table might still answer it. CTE aliases are not physical-table requirements.

Create one of three negative contexts:

| Negative type | Train | Validation |
| --- | ---: | ---: |
| Schema from a different domain, with disjoint table names | 1,891 | 186 |
| Different schema from the same domain, with disjoint table names | 1,000 | 100 |
| Original multi-table schema with a required definition removed | 109 | 14 |

Schema swaps prefer the same number of tables as the original when available.
Partial contexts retain at least one genuine definition. Retained table/column
definitions are not rewritten, and fixture INSERT values are excluded.

Each example keeps the source question and supplies an insufficient schema.
Messages contain only
`user` (budget, schema and question) and `assistant` (target); no system prompt is added.
The negative response explains which requested table definition is missing and
asks for it, rather than guessing SQL. This is a statement about the **provided
context**, not a claim that the real database lacks the table.

Mechanical checks verify the literal question reference, source-SQL reference,
absence of the table's definition, exactly three budget variants per source question,
complete explanations within their ceilings, context fit, and cross-split
source/donor IDs, families, domains, schemas and questions. Their intersections
are all zero. These checks are conservative construction rules, not exhaustive
natural-language semantic verification.

## Record format and training use

Use the `messages` role/content list as model input and supervision. Other
columns are audit metadata: `answerable`, `negative_type`, `missing_tables`,
`pair_id`, source/donor IDs, domain labels, schema groups and schema hashes.
Never feed answerability labels or missing-table metadata into the user prompt.
The user message contains the requested budget, provided CREATE schema and question.
`pair_id` is the legacy anchor identifier shared by all three responses;
`variant_id` distinguishes their budgets. There is no paired SQL answer here.

All targets end in natural-language clarification requests; none contains a SQL
answer. Loss should cover assistant responses, not the user prompt. Use either
combined `train.parquet`/`val.parquet` or the per-budget files, never both: they
contain the same rows. Choose a question and then a budget to avoid tripling its
sampling exposure solely because three response variants exist.

Keep this as a separate auxiliary bucket mixed with the regular SQL/chat data.
Its size does not prescribe a refusal rate for the whole training mixture.

Track correct abstention here, plus false abstention and SQL correctness on the
regular answerable SQL validation data. Reporting abstention recall alone would
reward a model that refuses every question.

## Reproduce

Local tooling uses the project's locked Python 3.13 environment. Remote work
uses Python 3.13.15, uv 0.13.7 and the same lockfile without the Torch dependency
group. The reasoning update uses two CPU cores and 4 GiB memory, without a GPU,
external generation API, training run or database writes.

```sh
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m pretraining_experiments.sft_abstention.launch --add-reasoning
```

This update is idempotent: it checks completed variants instead of tripling them
again. It preserves the previous files under `history/<manifest-hash>/` and
publishes the new manifest last. Source checksums and the exact final model
tokenizer fingerprint are verified. The original base builder still refuses
an existing directory; its count ceilings were 3,000/300 source questions.

The system messages and answerable controls originally present in v1 were
removed following the user's corrections. Existing active file paths are retained; old bytes are archived under
`history/<previous-manifest-hash>/` for provenance and are not training inputs.
Token counts, examples and checksums were refreshed at each change. Historical
`--remove-system` and `--abstention-only` operations apply to the old base format;
use `--add-reasoning` for the current dataset.

Question/schema/reference-SQL attribution:
[gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql/tree/740ab236e64503fba51be1101df7a1be83bf455d),
revision `740ab236e64503fba51be1101df7a1be83bf455d`, through the saved MySQL-tested
subset. This version does not depend on reasoning-trace content or use
`sql_explanation`. Full-source expansion to all 64,550 Meow reasoning records
has not run; regenerate this bucket if that parent pool/split changes.

See [takeaways](takeaways.md), [measured manifest](results/manifest.json),
[read-back verification](results/verification.json) and
[reviewable examples](results/examples.json). No SFT training has started.
