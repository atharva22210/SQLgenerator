# Sequential behavioral forgetting: no/low → high thinking

## Question and prediction

Does high-thinking-only full fine-tuning reduce previously learned no/low
thinking SQL correctness or instruction adherence? Predict worse no/low joint
success after the switch, particularly unwanted thinking on zero prompts.
These are predictions, not observed results; a small change is possible.

## Controlled settings

Start Stage 1 from `/vol/pretrained/final-1fa2fb849cc2/raw_init.pt`, not mixture
B's already mixed-budget checkpoint. Reuse A/B/C's tokenizer, architecture,
batch target 32,768 input tokens, seed 42, bf16, clip 1, Muon peak
`0.003*sqrt(2)`, hidden decay 0, companion AdamW peak `0.0003*sqrt(2)`,
embedding decay .01 and norm decay 0. These are recorded working settings,
not evidence of a completed optimum search.

Each stage receives 8M non-padding input tokens with 3% warmup then cosine
decay. Complete examples can overshoot a token stop slightly. Stage 1 samples
95% SQL / 5% abstention by example; each source uses zero/low equally. Stage 2
uses high SQL only, inheriting Stage 1 weights and resetting optimizer/schedule.
Resuming within Stage 2 preserves its optimizer, RNG and cumulative counters.
No chat, medium examples, or old-budget replay enters Stage 2.

SQL uses `qwen-coder7b-full-c200-plus-zero-v2/tokenized` (ceilings zero=0,
low=55, medium=79, high=512). Abstention uses the existing finalized shards
with its original low ceiling 400. Numeric quota 0.0 maps to zero and 0.3 to
low; these labels do not mean fractions of generated tokens.

## Frozen evaluation and metrics

Use the existing 576 populated-fixture SQL validation questions, each requested
as zero, low, and high (1,728 prompts). Reuse all 300 held-out abstention
anchors as zero and low (600 prompts). Total: 2,328 prompts per evaluation.
Schema/question, fixture bytes, tokenizer and decoding stay fixed.

Evaluate after Stage 1 and after Stage 2 reaches 2M, 4M and 8M input tokens.
Generation uses vLLM 0.11.0 / Transformers 4.56.2, greedy decoding, output cap
1,536, raw training-format token prompts, no additional chat template. Use
FlexAttention for a head size unsupported by FlashAttention. Check four-token
greedy parity against the native model before scoring each exported checkpoint.
[vLLM's head-size requirement](https://docs.vllm.ai/en/v0.11.0/api/vllm/v1/attention/backends/flash_attn.html).

Report separately for each thinking request:

- SQL result execution accuracy on isolated MySQL 8.4; compilation success is
  secondary. Preserve row multiplicity and reference ORDER BY behavior.
- Thinking-budget adherence: EOS, valid/no thinking block as requested, and
  the source's actual ceiling. These are upper limits, not minimum lengths.
- **Primary: SQL execution correctness AND thinking-budget adherence.**
- Stage 1 minus Stage 2 scores in percentage points. Pair every prompt ID;
  report correct→wrong, wrong→correct and lost/previously-correct counts.
- Median/p90 thinking length, unparseable thoughts, unwanted zero thoughts,
  format failures and truncations. Failed outputs stay in the denominator.
- Abstention detection and format compliance on unanswerable inputs; false
  abstention detection on answerable SQL. Detection is an explicit lexical
  missing-context proxy, not independent semantic review. Save all raw answers.

## Resource use, tracking and outputs

One A10 at a time, two 8M-token stages and four evaluations; MySQL runs on CPU.
No extra GPU smoke training is launched. Training histories and evaluation
summaries are saved as JSON/JSONL on the volume. Following the user's report
that the W&B trial ended, the launcher defaults to **offline** W&B: binary
tracking files also stay on the volume and nothing is uploaded. Online mode
is an explicit option only. No credentials enter source or logs.

vLLM uses 64 active sequences and a bounded 4,096-block KV cache (65,536 live
tokens). The initial attempt with automatic ~17GiB KV allocation failed during
the inference parity check; the completed Stage 1 weights remain unchanged.

Modal volume: `sqlgen-sft-data`, workspace `ansh251`, environment `main`.
Panel: `/vol/sft/sequential_behavioral_forgetting/<label>/evaluation/`.
Checkpoints: `/vol/sft/runs/sequential-forgetting-<label>-<stage>/latest.pt`.
Each evaluation has a separate immutable name under `/vol/sft/evaluations/`.

Launch from the locked local Python 3.13 environment:

```sh
uv run --locked modal run --detach --profile ansh251 --env main \
  -m SFT.sequential_behavioral_forgetting.run::run --label <unique-label>
```

## Limitations and next experiment

Single seed; one populated fixture per question does not prove SQL equivalence.
Natural low/high training bins can differ in question difficulty/domain, so
forgetting here measures the whole training switch, not only response length.
Stage 2 also stops abstention training: report abstention deterioration separately
rather than attribute it exclusively to thinking instructions. High-budget
adherence is a ceiling check and does not prove the model learned longer useful
reasoning. First establish Stage 1 competence before interpreting its loss.
After measuring this baseline, compare replay/other mitigation with the same
Stage 1 checkpoint, evaluation IDs and Stage 2 token budget.
