# SQL abstention through insufficient retrieved schema

## Question

Can we prepare SFT examples that request more schema context when the supplied
database schema does not support the user's SQL question, with the current
disjoint-domain train/validation policy?

## Prediction

Unmeasured learning hypothesis: insufficient-context examples mixed with the
regular answerable SQL corpus should teach schema dependence and reduce
fabricated SQL without encouraging blanket refusal.
No SFT run or numerical quality prediction is made in this preparation step.
Correct refusal and false-abstention rates must both be evaluated after SFT.

## Controlled settings

Source is the current retained MySQL pool and `splits-domain-v2` assignment,
not a fresh split of the augmented rows. Both source and donor stay in their
original split. Seed 42 deterministically orders anchors/donors. Caps are
3,000 training questions and 300 validation questions. The current update adds
zero/low/medium responses to each, without changing those question assignments.
Existing normal SQL/chat data are intact.

Only explicit table requests also referenced by the source SQL qualify. CTE
aliases are excluded. Negatives swap in an unrelated schema (different or same
domain) or remove a required definition from a multi-table context without
emptying it. Every negative keeps the original question. This auxiliary bucket
contains no answerable controls; those were removed following the user's
clarification. Normal answerable SQL examples remain in the main corpus.
The original targets used direct clarification requests. Current targets add
deterministic synthetic explanations of the visible missing-table check, plus
varied final clarification wording. They do not reuse the original SQL reasoning
or `sql_explanation`, which assume a sufficient source schema.
At the user's request, active records now contain only user and assistant
messages. No system instruction is inserted or moved into the user content.

Use the final pretrained model's exact 32K tokenizer, fingerprint
`05b8bb66ea18f8328e785424de06fd6653c9147a7dbe686a4dd1627e224e85a1`.
Full provisional role-header conversations include one EOS; no truncation.
The initial worker used four CPU cores and 8 GiB memory. The reasoning update
uses two CPU cores and 4 GiB in `ansh251/main`, without GPU or external LLM calls.

## Measured results

The current files retain the existing `abstention-v1` paths and contain
**9,000 train / 900 validation response variants**, representing the same
**3,000 / 300 distinct source questions**. Each requested budget has 3,000 train
and 300 validation rows. All responses remain abstentions; no system messages
or SQL answers are present. The combined and per-budget Parquets contain the
same records and must not be sampled together as additional data.

| Budget | Reasoning ceiling | Train tokens: min–max (mean) | Validation tokens: min–max (mean) |
| --- | ---: | ---: | ---: |
| zero | 0 | 0–0 (0) | 0–0 (0) |
| low | 400 | 27–65 (37.41) | 29–66 (37.72) |
| medium | 450 | 98–209 (119.90) | 98–174 (119.32) |

Abstention budgets are requested **ceilings**, with no minimum length or padding.
Normal SQL's original measured trace bins remain unchanged. Medium explanations
add actual visible column names and the lack of a supplied mapping; zero omits
the thinking block. All assistant responses echo the requested budget, and low/
medium put the clarification after `</think>`. Wording varies deterministically
across eight final-response patterns and independent explanation choices.
All conversations fit in **405 tokens or fewer**, including one final EOS.

The in-place update archives the previous manifest and data under
`history/<previous-manifest-hash>/`. Read-back verification confirms every
question, supplied schema, missing-table label, source/donor identity and split
assignment is preserved. Token counts and all three variants are rechecked.

Evidence: [reasoning/previews preparation job](https://modal.com/apps/ansh251/main/ap-Uz1EDzR76TLclyIllnumA2),
call `fc-01M9BMV1C1J92ES88H5DPDRF1F`; [manifest](results/manifest.json),
[verification](results/verification.json), and local abstention previews
[zero](examples/zero/examples.json), [low](examples/low/examples.json),
[medium](examples/medium/examples.json). Normal SQL previews include unchanged
source records and `messages` rendered with the same role/content formatter as
abstention. Their training Parquets retain structured source columns, and the
formatter converts these to a conversation. The earlier response-only preview
did not show the requested user/assistant structure and was corrected without
changing SQL or reasoning text. Every stored abstention message remains byte
for byte equivalent under the shared renderer. See
[normal low](../sft_data_analysis/examples/low/examples.json),
[medium](../sft_data_analysis/examples/medium/examples.json), and
[high](../sft_data_analysis/examples/high/examples.json).

Fifteen focused tests pass. The full suite runs 262 tests: 261 pass and one
CUDA-dependent test is skipped. New checks cover in-place update/idempotence,
recoverable prior bytes, preserved anchors, budget completeness, stale token
counts, changed evidence, response variation and unchanged normal SQL files.

### Historical base preparation

Eligible anchors: **3,647 train / 435 validation**. The conservative literal
requirement excludes 36,112 / 4,103 other parent questions from this augmentation;
those questions remain in the original SQL dataset.

| Output | Source questions | Abstain targets | Answerable controls | Total rows |
| --- | ---: | ---: | ---: | ---: |
| Train | 3,000 | 3,000 | 0 | 3,000 |
| Validation | 300 | 300 | 0 | 300 |

Negative types are **1,891 / 186** different-domain schema swaps,
**1,000 / 100** same-domain schema swaps and **109 / 14** incomplete schemas
(train / validation). The first version also added 3,000 / 300 matching-schema
SQL controls. Those were extra to the user's intended abstention-only bucket
and are archived, not part of the active files.

The construction audit reports **zero** cross-split overlap in source/donor IDs,
schema families, domain labels, questions and supplied-schema hashes. All
conversations fit 4,096 tokens under the provisional format. Source and saved
output checksums are verified; read-back files pass the strict abstention/leakage audit.
The original system-message format measured 100–313 training tokens (mean
146.59) and 103–237 validation tokens (mean 144.98). After removing all 6,600
system messages, the historical mixed bucket measured 51–264 tokens in training
(mean 97.59) and 54–188 in validation (mean 95.98). After removing only the
answerable controls, the base dataset measured **72–182 tokens** in training (mean
**98.51**) and **75–157** in validation (mean **97.53**), including one final EOS.
Read-back comparison confirms every retained negative's question, schema,
assistant target, label, split assignment and token count is unchanged.

Stored in Volume `sqlgen-sft-data`, workspace `ansh251`, environment `main`:
`/sft/sft-prep-20261206-v1/abstention-v1/{train,val}.parquet`.
The base files were **561,101 and 62,889 bytes**. The original system-message files
(961,158 / 97,158 bytes) and the subsequent no-system mixed files
(947,209 / 96,600 bytes) are archived with their manifests under the dataset's
checksum-addressed `history/` directory. That update's backup was
`history/2427733ee595579e/`. Active paths, metadata and examples are updated.

Evidence: [completed Modal preparation app](https://modal.com/apps/ansh251/main/ap-yiFpkMBr21WilaqdXiJA2l),
call `fc-01M9BD6HSG8TJFZ5K37RV24DR2`; the
[system-removal job](https://modal.com/apps/ansh251/main/ap-rRgkLYPm32ycUAZkdO9YDc),
call `fc-01M9BF3ECHP5JZMD8MNYNGXFQS`; the
[control-removal job](https://modal.com/apps/ansh251/main/ap-nXBTAToBJN1nSAi6DiDIVN),
call `fc-01M9BFVG5XM2MZ3RRFBZ7619E8`;
[manifest](results/manifest.json), [verification](results/verification.json),
and [examples](results/examples.json).

At that point, nine focused tests passed. The full suite ran 256 tests: 255 passed and one
CUDA-dependent test is skipped. Migration tests verify target/label preservation,
control removal, recoverable backups and idempotence. No model code, optimizer, vocabulary or existing
dataset split was modified, and no SQL was executed.

## Explanation

Random question/schema mismatches alone can produce false negatives: two
differently named tables might contain enough information for the same request.
The explicit table-name requirement and source SQL references give an
inspectable reason to ask for more context. Same-domain and partial-schema
cases reduce reliance on a broad topic mismatch alone. Normal SQL examples
provide answerable supervision separately. The desired behavior
is supervised through assistant targets without a system-message instruction.

## Limitations

This is strict literal-table/schema-definition supervision, not a complete
semantic unanswerability dataset. Ambiguous business rules, missing columns,
synonymous table mappings and live retrieval failures are not labeled here.
The source SQL helps identify intended physical tables; historical execution
does not independently establish its semantic correctness.
Only 14 validation negatives have a removed-table context, so that slice is
small. Validation anchors come from the existing SQL validation pool and are
not an independent new test set. Learned abstention remains unmeasured.
Synthetic explanations are rule-based and fact-grounded, but their language
diversity is limited to compositional templates and has not been independently
human reviewed. Requested budget ceilings differ from the SQL length-bin labels;
the eventual SFT trainer must make that distinction explicit.

## Next experiment

Freeze the shared SFT message format, assistant loss mask and SQL/chat/auxiliary
sampling proportions. Measure negative abstention recall, false refusal on
regular answerable SQL validation data and SQL correctness on held-out domains.
Decide whether additional natural-language/partial-schema cases are warranted
from observed failures, and regenerate when the full SQL source pool expands.
