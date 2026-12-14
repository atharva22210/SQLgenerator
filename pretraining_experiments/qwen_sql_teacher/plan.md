# Qwen SQL teacher: regeneration, execution agreement, and new thinking bins

## Question and prediction

Can a frozen Qwen teacher replace noisy normal-SQL SFT labels while retaining
validation examples only when its query produces the same
MySQL result as the old target? The baseline is the unchanged domain-split SQL
bundle. We predict some incorrect labels will be replaced, but **neither teacher
output nor matching a small fixture proves semantic correctness**. No quality,
retention, throughput, or cost result is claimed before generation.

## Final keep/drop policy

Updated: all three training groups use Qwen targets without agreement filtering.
Only validation uses MySQL-result agreement. The earlier 100-task pilot used the
previous high-training agreement rule; its historical 81-retained count is preserved.
Replaying that pilot under the finalized rule retains 96 and drops four validation examples.

These rows refer to the **original** source groups, before any new thresholds.

| Original split/group | Teacher response used | MySQL result agreement required? |
| --- | --- | --- |
| Train low | New reasoning and new SQL, together | No |
| Train medium | New reasoning and new SQL, together | No |
| Train high | New reasoning and new SQL, together | No |
| Validation low | New reasoning and new SQL, together | Yes; otherwise drop |
| Validation medium | New reasoning and new SQL, together | Yes; otherwise drop |
| Validation high | New reasoning and new SQL, together | Yes; otherwise drop |

Qwen is never shown the old target, its explanation, reasoning, or fixture
INSERT values. It receives the same saved CREATE-only schema and question that
the student receives, plus teacher-only system instructions to generate one MySQL answer and a
`<think>...</think>` explanation followed by `<sql>...</sql>`. The original group selects qualitative length guidance in that system instruction:
low aims for 1-2 concise sentences, medium for 3-5, and high for 6-10 when warranted.
There is no hard sentence minimum: simple tasks should not be padded. These are
new teacher-generation instructions; the source Parquets contain no original
per-question system prompts to borrow. Old numeric token ceilings are omitted
because new thresholds will be chosen later. Student exports still contain only
user and assistant messages; teacher system instructions are not training turns.

All raw responses are retained byte-for-byte in the generation journal. Complete
responses with valid format and one read-only parsable query are eligible for
the table above. Truncated, malformed, or unsafe-query responses are quarantined
with a reason; they are never silently repaired, truncated, or substituted with
old traces. SQL parsing is an integrity check, not a MySQL compilation pass or
semantic review of training outputs.

This pass covers normal positive-reasoning SQL only. Existing optional zero,
SmolTalk, and abstention datasets remain separate; there is no previous SQL
reference target for applying this rule to an abstention. No training launch,
dataset promotion, or automatic upload to Hugging Face is part of this step.

## What “outputs agree” means

1. Start an isolated MySQL 8.4.13 server on CPU, with no public/network endpoint.
2. For each required pair, create a fresh database from the original question's
   untouched CREATE/INSERT fixture. Apply the existing SQL execution guard.
3. Run both queries against that same data using SELECT-only credentials and
   read-only transactions. Each query has a 5-second timeout and a 10,000-row
   comparison cap. Exceeding a limit is an unsuccessful comparison, not a match.
4. Compare column count, column positions, and returned values. Ignore column
   aliases. Preserve NULLs, string case, and duplicate row multiplicity. Treat
   equal integer/decimal/floating values as equal, without numeric tolerance.
5. Compare row order when the original outer query has ORDER BY. Otherwise use
   duplicate-aware multiset equality. Ordered ties are conservative; alternate
   valid tie orders may be rejected. This is NOT a parsed-SQL equality test.

Two empty results match if their column counts match. Two all-NULL results may
also match. Accept these under the requested policy, but count them separately
as weak evidence. This matters especially for empty fixtures and old fixture
dates combined with `CURRENT_DATE`. Matching outputs can preserve a shared
mistake; do not name the resulting validation set “verified correct.”

Reference/teacher/fixture failures have separate reasons. Infrastructure failures
stop the current comparison batch for resume rather than becoming mass drops.
The original full validation split stays frozen for retention and selection-bias
analysis. No disagreement is moved into training, and splits are never recomputed.

## Frozen inputs and specifications

- Workspace/environment: `ansh251/main`; data Volume: `sqlgen-sft-data`.
- Bundle: `/vol/sft/sft-prep-20261206-v1/`.
- Inputs: checksum-verified `splits-domain-v2/sql/{train,val}/{low,medium,high}.parquet`.
- Execution fixtures: checksum-verified `prepared/mysql-candidates.parquet`,
  joined by source ID. INSERT rows are execution-only, not teacher input.
- Historical eligible positive-reasoning tasks: **39,749 train + 4,535 validation
  = 44,284 generations** if the mounted manifest still matches those counts.
  The code reads actual counts rather than hardcoding them. This is one new
  response per existing positive task, not three responses per question.
- Teacher: `Qwen/Qwen2.5-Coder-7B-Instruct`, revision
  `c03e6d358207e414f1eca0bb1891e29f1db0e242`.
- Exactly **one L4 GPU**, one vLLM process, tensor parallel size 1, BF16 weights.
  A 7.61B model needs approximately 14.2 GiB for BF16 weights alone; actual KV
  cache/runtime fit on a 24-GB L4 must be measured. No quantization is assumed.
- Python 3.12 in the isolated inference image, vLLM 0.11.0, Transformers 4.57.6;
  CUDA 12.8.1 base. Student/CPU tooling retains the project's Python 3.13 lockfile.
  SQLGlot 30.31.0, PyArrow 26.0.1 in the GPU image; CPU versions follow `uv.lock`.
- Temperature 0, top-p 1, seed 42, 4,096 teacher context tokens, at most 2,048
  generated **teacher** tokens, 16 live sequences, batches of 64 requests,
  90% GPU memory utilization, eager mode and prefix caching.
- The generation limit is a safety cap, NOT a new thinking threshold. No prompt
  truncation. Length-stopped generations are quarantined.
- Original source IDs, domains and schema families remain disjoint. A job
  fingerprint binds the inputs, code, model SHA and settings. A changed setting
  requires a new output name. Greedy generation is not a guarantee of bitwise
  reproducibility across different hardware/batching/library builds.

## Stages and files

Everything is written below the new directory:

```text
/vol/sft/sft-prep-20261206-v1/qwen_teacher/OUTPUT_NAME/
  job.json, inputs.parquet      frozen inputs/settings and provenance
  raw/000000.json ...           exact responses, stop reasons, token counts
  generation.json              generation timing and measured throughput
  comparisons/000000.json ...   actual MySQL comparison decisions
  execution.json               server/mode and execution outcome counts
  decisions/000000.json ...     keep/drop reason for every task
  analysis/part-*.parquet       retained bodies + student reasoning/SQL/body IDs
  analysis/manifest.json        length statistics; thresholds=null, ready=false
  tokenized/                   created only with explicit new thresholds
    thresholds.json
    sql/{train,val}/{low,medium,high}/part-*.parquet
    manifest.json              ready=true only after a complete export
```

GPU generation is followed by CPU MySQL comparison, then CPU token accounting;
the GPU is not reserved for those CPU stages. Persistent model/cache files use
`sqlgen-qwen-teacher-cache`. Each committed generation/comparison batch resumes
without recomputing completed batches. An interrupted token-analysis stage can
be rerun without generating the teacher again. No source dataset is overwritten.

## Choosing new thresholds AFTER tokenization

**Finalized:** 1–55 / 56–79 / 80–512 tokens. The user delegated the choice, and
all 42,720 retained SQL responses are now exported and verified; see
[takeaways.md](takeaways.md) for counts and the ready dataset path.


First measure retained reasoning, SQL, and assistant body tokens with the exact
32K pretrained student tokenizer, fingerprint
`05b8bb66ea18f8328e785424de06fd6653c9147a7dbe686a4dd1627e224e85a1`.
This analysis tokenization is not yet a training-ready budgeted dataset.

Report min/max/mean, p25/p33/p50/p66/p75/p90/p95/p99 for reasoning lengths, plus
separate statistics by original group and split. Check whether the three teacher
styles produce visibly different distributions; qualitative prompts do not
guarantee distinct or non-overlapping token lengths. Training-only p33/p66 values
are suggestions for reasonably populated bins; do not adopt them automatically
or choose thresholds using validation performance. Very narrow bins or a long
tail may justify different cuts after inspecting examples. The user delegated the choice of all three ceilings after these measurements.

Then assign NEW low/medium/high bins by measured student reasoning length.
Each example inherits its existing train/validation assignment. The agreement rule stays split-based: all training groups keep teacher targets,
while every validation group must pass the result comparison.

Export adds only the new `<budget>...</budget>` wrapper and corresponding user
instruction; the stored teacher reasoning/query body is unchanged. Reuse the
shared assistant-only encoder, EOS rule and unshifted labels. Drop whole examples
outside the chosen high ceiling or 4,096-token student context, with counts; no
clipping. The resulting SQL-only manifest is compatible with
`training.sft_dataset.iter_examples`. Existing chat/abstention buckets remain
available at the old tokenized root and must be combined explicitly by the SFT
experiment's data loader.

## Metrics, time and cost

Log generation tokens/sec and phase seconds, raw completions/truncations,
retained/dropped counts and reasons, agreement and weak-empty/NULL matches by
original split/group, and the new length distributions. Report domain/complexity
retention before interpreting validation performance: filtering can change its
difficulty. No throughput, wall-time or dollar estimate is presented as measured
until a bounded pilot runs. One GPU is a capacity limit, not a proof of lower
total cost than a faster GPU.

If desired, use a separate 100-task pilot output to measure actual generation
time. Estimate full generation time from actual output tokens/sec plus startup;
use the account's actual L4 rate, and add CPU comparison/tokenization and cache
storage charges. Do not multiply the 2,048-token cap by every task as though it
were their measured average. No paid LLM API or model-review key is needed.

## Commands

Run from the checkout containing this implementation, with the project venv.
The first command is a bounded CPU-only executor check, not a teacher run.

```sh
.venv/bin/modal run --profile ansh251 --env main \
  -m pretraining_experiments.qwen_sql_teacher.mysql_check

# Optional throughput pilot; source IDs selected deterministically.
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m pretraining_experiments.qwen_sql_teacher.launch \
  --output-name qwen-coder7b-length-pilot --limit-tasks 100

# Full generation, conditional result filtering, and token-length analysis.
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m pretraining_experiments.qwen_sql_teacher.launch \
  --output-name qwen-coder7b-full
```

The selected thresholds are now finalized. The CPU-only export command is:

```sh
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m pretraining_experiments.qwen_sql_teacher.finalize \
  --output-name qwen-coder7b-full-c200 \
  --low-max 55 --medium-max 79 --high-max 512
```

Resume by repeating exactly the original command/output name. A pilot export
must repeat `--limit-tasks 100` to retain the same job fingerprint. A separate
job is required for a different prompt/model/settings, not a `v2` overwrite of
the current training data.

## Sources

- [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)
- [vLLM offline inference and chat-template usage](https://docs.vllm.ai/en/v0.11.0/getting_started/quickstart.html)
- [Modal vLLM deployment patterns](https://modal.com/docs/examples/vllm_inference)
