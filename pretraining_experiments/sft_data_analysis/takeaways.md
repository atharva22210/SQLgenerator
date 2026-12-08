# Existing SFT reasoning lengths and new-workspace data preparation

Current SQL dataset: **splits-domain-v2**, with disjoint training/validation
domain labels. Original length-audit and v1 split results below are preserved
as history; the current counts appear under the domain-holdout results.

## Question

What low/medium/high length thresholds fit the supplied MySQL reasoning traces
when tokenized with the final 48.56M model's tokenizer? Can the selected SQL and
chat sources be retained reproducibly in the new Modal workspace `ansh251`?
After approving thresholds, how should these examples be separated into
budget buckets and training/validation sets without splitting related tasks?

## Prediction

No numerical length-distribution prediction was registered. This is a
descriptive data audit, not a training or quality comparison. Reasoning is used
as supplied, following the user's decision; semantic review and rewriting are
outside this milestone.
The follow-up split targets 10% validation per reasoning budget or chat source;
whole-group separation takes priority over exact percentages. No model-quality
prediction is made by this dataset preparation step.

## Controlled settings

Pinned Gretel original train/test and reasoning-enhanced training sources;
45,000 joined SQL candidates from the prior MySQL-executed SFT partition;
44,985 supplied traces and 15 missing traces. Original explanations are retained
only in source data. The final model's 32,768-token BPE fingerprint is verified
before encoding. No padding or truncation; no new special tokens or vocabulary
changes. JSON reasoning steps are rendered as newline-separated original text.
Trace lengths exclude schema, question, SQL, structural tags and EOS.

The provisional full-sequence template uses MySQL dialect, CREATE schema
definitions, question, and an Assistant header; no budget instruction yet.
Targets are direct SQL or supplied reasoning plus SQL, with EOS. Fixtures stay
in the source files and INSERT values are omitted from prompt schemas.

Modal destination: `ansh251/main`, Volume `sqlgen-sft-data`, bundle
`/vol/sft/sft-prep-20261206-v1`. Chat uses the pinned smol-smoltalk train/test
shards, four CPU cores and a provisional plaintext role-header format. Actual
model weights are not copied or trained in this milestone.

For the follow-up, the user approved low 1–400, medium 401–450 and high 451–1,024.
Seed 42 assigns connected SQL families before response variants are written.
Families link shared normalized CREATE definitions, lexical SQL answers and
normalized questions. Chat is split from published train by first-user prompt,
with exact-conversation deduplication and published test prompts reserved.
Over-context chat conversations are excluded whole from prepared files; source
shards are retained intact. The algorithm targets roughly 90/10 per label.

The user subsequently chose disjoint SQL domains. The v2 policy reserves ten
of the 100 exact domain labels using seed-42 hash order, assigns their tasks to
validation, and excludes training-domain tasks whose v1 schema families touch
validation. Chat split, tokenizer and reasoning thresholds are unchanged.

## Measured results

All 45,000 SQL candidates were processed. There were **0 malformed traces**;
15 tasks have no added trace and retain their direct SQL response.

| Supplied reasoning content | Tokens |
| --- | ---: |
| Minimum | 231 |
| Mean | 432.923 |
| 25th percentile | 381 |
| Median | 423 |
| 75th percentile | 476 |
| 90th percentile | 532 |
| 95th percentile | 568 |
| 99th percentile | 647.16 |
| Maximum | 932 |

All **45,000 direct** and **44,985 reasoning** sequences fit within 4,096
tokens under the provisional template. The longest complete reasoning sequence
was **1,210 tokens**. Direct targets average 38.388 tokens including tags/EOS;
reasoning targets average 476.314. These measurements do not fix a final chat
template or prove downstream quality.

Thresholds proposed at the initial audit, **subsequently approved by the user**:

| Mode | Reasoning content length | Available responses | Share of positive traces |
| --- | --- | ---: | ---: |
| Zero | 0; SQL-only target | 45,000 | Separate mode |
| Low | 1–400 | 16,377 | 36.41% |
| Medium | 401–450 | 12,553 | 27.90% |
| High | 451–1,024 | 16,055 | 35.69% |

There are no observed positive traces below 231 tokens; the low interval does
not imply such examples exist. A high cap of 1,024 covers all observed traces.
Exact near-tertile cutoffs 395/455 yield 15,036 / 14,981 / 14,968 responses.
The simpler 400/450 cutoffs were recommended and then selected by the user.
Their mean reasoning lengths are 361.89 / 424.52 / 511.96 tokens. These are
compact length categories: even the observed low examples require at least
231 tokens, and most high examples are much shorter than the proposed cap.

The initially plausible 512/768 cutoffs produce 38,762 / 6,190 / 33 responses,
leaving only 0.073% in high. At 512/1,024 there are no high examples. These
large cutoffs would not provide three well-represented positive categories.

The CPU audit also processed every smol-smoltalk conversation:

| Split | Conversations | Mean tokens | Median | 95th percentile | Maximum | Fits 4,096 | Over 4,096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 460,341 | 918.51 | 900 | 1,463 | 30,936 | 456,166 | 4,175 |
| Test | 24,229 | 911.31 | 900 | 1,464 | 33,151 | 24,029 | 200 |

These count full conversations under the provisional role-header template,
including one EOS. Assistant content alone averages 665.30 tokens per training
conversation and 663.24 per test conversation. These are chat response lengths,
not separately identified thinking traces, so the SQL reasoning tiers do not
apply to them. Long conversations are preserved and flagged, not truncated.

The full raw sources, prepared SQL candidates, exact tokenizer, SQL token IDs,
chat lengths and statistics are saved in the new Volume. The completed worker
verified source checksums and all expected row counts; the remote SQL statistics
were read back and matched the local report byte for byte.

Evidence: [completed Modal app](https://modal.com/apps/ansh251/main/ap-Js4qgkTX7EYMBUvKYj1aLx),
call `fc-01M93SDGHVHZ75HT0S7A836SFQ`,
[workspace verification](results/bundle-verification.json),
[SQL measurements](results/sql-statistics.json),
[proposed tier measurements](results/proposed-tier-statistics.json),
[chat measurements](results/chat-statistics.json), and
[pinned chat sources with checksums](results/chat-source-manifest.json).
Pinned source revisions and the bundle layout are in the [README](README.md).

### Finalized grouped split

The subsequent CPU job completed and saved the following example counts:

| Dataset bucket | Train | Validation | Total |
| --- | ---: | ---: | ---: |
| SQL low: 1–400 reasoning tokens | 14,727 | 1,650 | 16,377 |
| SQL medium: 401–450 | 11,298 | 1,255 | 12,553 |
| SQL high: 451–1,024 | 14,448 | 1,607 | 16,055 |
| All supplied SQL traces | 40,473 | 4,512 | 44,985 |
| smol-smoltalk conversations | 396,890 | 44,097 | 440,987 |
| Main SFT examples | **437,363** | **48,609** | **485,972** |

There are **45,000 distinct SQL question texts**, of which 44,985 have a supplied
trace and 15 do not. The selected pool comes from the previous MySQL-tested
45,000-task SFT partition, rather than every row in the 64,550-row reasoning
source. Unmatched source rows are not classified as MySQL-incompatible.
The 33,580 connected SQL families have **zero train/validation overlap**;
the largest family has 119 tasks. Keeping families whole gives validation
slightly more than exactly 10% of the positive traces.

The optional zero-response set contains **40,487 train / 4,513 validation**
SQL-only responses, including the 15 tasks without traces. Each inherits the
same split as its reasoning counterpart. These are excluded from the main
totals above: enabling zero would create 89,985 SQL response variants across
train/validation, still only 45,000 questions, not 89,985 distinct questions.

Prepared smol-smoltalk test has **24,028 conversations**, kept separate from
training and validation. Of published train, 15,123 records share a reserved
published-test opening prompt, 4,175 exceed context and 56 are duplicate complete
conversations. Published test excludes 200 over-context records and one exact
duplicate. These exclusion counts are mutually exclusive; the source files
retain every original record. Retained chat prompt groups have **zero overlap**
between every pair of train, validation and test. A chat datapoint counts a
whole conversation, not an individual turn.

Data location: Volume `sqlgen-sft-data` in `ansh251/main`,
`/sft/sft-prep-20261206-v1/splits-v1/`. Files include six reasoning-budget
Parquets, three chat Parquets, the optional zero set, assignment audits and a
manifest published after all output hashes were calculated. Eighteen input files
passed checksum verification before splitting.
The saved manifest and both assignment files were read back from the Volume;
their contents/checksums matched. No normalized SQL question matched a retained
chat opening-prompt key in the cross-source audit.

Evidence: [completed split app](https://modal.com/apps/ansh251/main/ap-5mhi8e6DwxAQQJmJOjR8lm),
call `fc-01M93TY6G0T594XC5VPNKWZDVZ`,
[final split manifest](results/splits-v1-manifest.json) and
[read-back verification](results/splits-v1-run.json). These are text Parquet
datasets with labels and provenance, not concatenated/masked training binaries.

### Current split: disjoint SQL domains

The domain holdout has **90 training labels / 10 validation labels**, with
**zero label overlap and zero retained schema-family overlap**. Selection uses
the fixed hash order documented in `domain_split.py`, not model outcomes.

Validation labels: arctic research, cultural preservation, fashion retail,
government services, human resources, justice, maritime, nonprofit operations,
oil and gas, and sustainable infrastructure. The remaining 90 labels are used
for SQL training. All seven source complexity categories remain represented
in both sets; their frequencies are not constrained to match.

| SQL reasoning budget | Train | Validation | Additionally excluded |
| --- | ---: | ---: | ---: |
| Low: 1–400 tokens | 14,454 | 1,778 | 145 |
| Medium: 401–450 | 11,099 | 1,277 | 177 |
| High: 451–1,024 | 14,196 | 1,480 | 379 |
| Total supplied traces | **39,749** | **4,535** | **701** |

The source pool still has 45,000 tasks and 44,985 traces. In total, 703
training-domain tasks were excluded to prevent their schema families from
crossing into validation: 701 have traces and two lack traces. They are retained
in the raw sources and the assignment audit records the exclusion reason.
Ten missing-trace tasks remain in training and three in validation.
The optional zero set therefore has **39,759 train / 4,538 validation** rows.

Chat retains v1's **396,890 train / 44,097 validation / 24,028 test**
conversations. Main SQL-plus-chat counts are now **436,639 training** and
**48,632 validation** examples, excluding optional zero responses.

The current dataset is stored at
`/sft/sft-prep-20261206-v1/splits-domain-v2/` on `ansh251/main` Volume
`sqlgen-sft-data`. The v2 manifest references existing v1 chat files rather than
duplicating them. Its `files` entry paths resolve relative to the preparation
bundle, not the v2 directory. SQL examples include domain/complexity metadata.
Ten SQL input files were checksum-verified; inherited chat sizes and row counts
were checked against v1 and their original hashes were retained.

Evidence: [completed domain split app](https://modal.com/apps/ansh251/main/ap-bzgBvymE2Faq1sja49wdCD),
call `fc-01M93WKCZQYCHDB8BMP5APHCJG`,
[domain manifest](results/splits-domain-v2-manifest.json), and
[Volume read-back audit](results/splits-domain-v2-run.json). The stored manifest
and assignment checksum match the local audit; domain/family intersections
were checked again from the saved task assignments.

## Explanation

The supplied synthetic traces have a fairly concentrated length distribution,
so thresholds around the observed middle separate the existing examples more
evenly. This labels observed length; it does not establish that a longer trace
is a better explanation, a harder task, or a more effective inference budget.
The zero-response mode supplies direct SQL for the same task rather than
claiming additional distinct questions.

The current domain holdout tests SQL generation on reserved source domain
labels. Purging cross-domain schema families prevents the same table/query
family from undermining that separation. This deliberately changes validation
composition: for example, aggregation is about 26.0% of SQL training versus
32.1% of validation. A future quality difference cannot be attributed solely
to domain novelty because complexity frequencies also change.

## Limitations

The MySQL labels rely on historical successful execution on the saved fixtures
and SQL mode; no SQL was rerun and no reasoning was semantically reviewed.
The initial length statistics cover the unsplit candidate pool. Final chat mix,
assistant masks, and full formatted context checks remain later steps. Prepared
chat files exclude conversations over 4,096 under the provisional template;
context lengths must be rechecked under the final training format. Many tasks
have one positive trace plus an optional zero mode; no missing short/medium/long
variants were synthesized. Grouping does not establish that every semantic
paraphrase or renamed schema was detected, or that SFT validation examples were
absent from pretraining. SQL test and RL fixtures remain outside this pool.
Domain separation applies only to the SQL `domain` column: related labels such
as nonprofit/nonprofit operations are not merged into semantic topics, and
general chat or pretraining may still contain the reserved subjects.

## Next experiment

Finalize budget instructions, chat formatting, assistant loss masks and SQL/chat
sampling proportions, then recheck context fit. Separate buckets let the trainer
sample budgets and chat independently rather than fixing their mixture from raw
file sizes. Measure SQL execution accuracy, chat
behavior, generated reasoning lengths and budget adherence when SFT is run.
No SFT run is submitted by this preparation code.

Validation: the initial audit's full local suite ran 231 tests with one
CUDA-dependent skip. The grouped-split follow-up ran 14 focused tests and the
full 238-test suite: 237 passed, one CUDA-dependent skip. The restricted full
run initially blocked existing loopback HTTP, offline W&B and shared-memory
tests; all executed tests passed when rerun with the required local permissions.
No model code, optimizer, or shared training loop was changed.
The domain-holdout follow-up passed 19 focused tests and the full 243-test suite:
242 passed and one CUDA-dependent test was skipped.
