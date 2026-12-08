# Final SFT message tokenization

## Question

Do saved training IDs contain the agreed user/assistant format, budget labels,
optional thinking and SQL/clarification/chat responses, with correct assistant
loss labels for the existing Transformer?

## Prediction

Every kept example should decode exactly to its formatted conversation. User
content and role headers should be masked, while every assistant body and EOS
should be supervised. Source split assignments should remain unchanged.
This is preprocessing verification, not a prediction of trained SFT quality.

## Controlled settings

- Workspace `ansh251`, environment `main`, Volume `sqlgen-sft-data`.
- Bundle `/vol/sft/sft-prep-20261206-v1`; final output `tokenized/`.
- Exact pretrained 32,768-token BPE; fingerprint
  `05b8bb66ea18f8328e785424de06fd6653c9147a7dbe686a4dd1627e224e85a1`.
- Context 4,096; EOS ID 0, padding ID 1; no automatic BOS or new vocabulary.
- Normal SQL: zero/low/medium/high; abstention: zero/low/medium; chat: zero.
- Original normal SQL and abstention source manifests are checksum-bound.
- The user chose to exclude whole system-containing chat conversations, keeping
  raw sources. Complete chat turns are retained; no thoughts are fabricated for
  ordinary chat. Each chat assistant turn gets a zero-budget label.
- One CPU worker: four cores, 8 GiB memory, no GPU or training run.

Text uses `User:\n` and `Assistant:\n` role headers. SQL responses contain
`<budget>`, optional `<think>...</think>` and then `<sql>`. Abstentions instead
end with a varied clarification. Zero has no thinking block. Each assistant
turn ends with `<|endoftext|>`.

Headers and content are separate BPE segments to make loss boundaries exact.
`prompt_ids` uses identical boundaries at inference. Labels align with input IDs
and contain -100 outside assistant bodies/EOS. The existing Transformer shifts
labels once inside `forward`.

## Measured results

Six focused tests pass. The full suite runs 268 tests: 267 pass and one
CUDA-dependent test is skipped. Model integration checks actual loss against
masked cross entropy, right-padding masks and finite backward gradients.
Local checks with the exact pretrained tokenizer verify decoded text and
inference-prefix equality for 24 real SQL previews spanning all four budgets.

Remote preprocessing and independent persisted-file verification completed.
The saved manifest has `ready: true`, covering **17 buckets and 79 shards**.

| Tokenized response rows | Train | Validation | Reserved chat test |
| --- | ---: | ---: | ---: |
| Normal SQL: zero plus supplied reasoning variants | 79,508 | 9,073 | — |
| Abstention: zero/low/medium variants | 9,000 | 900 | — |
| Chat: eligible complete user/assistant conversations | 334,209 | 37,118 | 20,329 |

All SQL and abstention source rows were retained. Chat excludes 62,679 / 6,979 /
3,689 system-containing conversations and 2 / 0 / 10 incomplete role-order
conversations in train / validation / test. No additional length exclusions
were needed. Raw sources are unchanged.

Across all splits, output contains **404,042,402 input tokens** and
**328,882,655 supervised tokens**, occupying 1,150,357,394 Parquet bytes.
These are corpus totals, not tokens consumed by a model training run. Maximum
sequence length is **4,075**. Source-ID/exclusion coverage, every shard hash,
and 51 sampled stored token/label decodes were independently verified. SQL plus
abstention families have zero train/validation overlap; chat groups have zero
overlap between every pair of splits.

Evidence: [final manifest](results/tokenization-manifest.json),
[persisted-file verification](results/tokenization-verification.json).
Manifest SHA256:
`7330d96ce653387021650d3d901497c4329b6dd08477b1e43dae994838a458b3`.
[Modal job](https://modal.com/apps/ansh251/main/ap-TrAkDgsNQL3oxyDCYx9MyK),
call `fc-01M9BPVTMCNZJH41Y86F56H7QW`.

The preliminary chat inventory found 62,679 / 6,979 / 3,689 conversations with
system messages in train / validation / published test. Final retained counts
and the additional role-order exclusions are reported above.

## Explanation

Readable JSON and token-length statistics alone do not establish training
readiness. The pipeline writes `input_ids`, aligned `labels`, assistant spans,
source identities and token counts. Every example is decoded back and every
written Parquet list is read back before its shard is published.

Checkpoints cover 8,192 source rows each. Resume verifies completed shard hashes
and source/template identities. `progress.json` indicates ongoing work; only a
completed `manifest.json` with `ready: true` is usable by the SFT loader.
Original analysis IDs remain historical audit artifacts.

## Limitations

Files contain unpacked examples. Right-padding is supported; document packing
must preserve attention boundaries and masks. Length is checked after final
formatting with no truncation. Source curation and deduplication limits remain;
tokenization does not prove target correctness or learned budget adherence.
Checkpoint transfer and a full SFT training launcher are separate work.

## Next experiment

Use the final manifest and `training.sft_dataset` reader/collator in approved
Day 2 SFT experiments. Use the same inference `prompt_ids` serializer and report
SQL correctness, abstention/false refusals, chat quality and actual reasoning
lengths separately from tokenization correctness.
