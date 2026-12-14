# Qwen teacher regeneration: implementation checks

## Question

Can we enforce the requested conditional MySQL-result agreement policy while
preserving Qwen response bodies and postponing thinking thresholds?

## Prediction

The pipeline should retain well-formed low/medium training generations without
reference agreement and require actual output agreement for original high
training plus all validation groups. The quality impact is unmeasured.

## Controlled settings

See [plan.md](plan.md) for the pinned model, one L4, vLLM settings, unchanged
domain split, frozen raw outputs, MySQL comparison and student tokenizer.

## Measured results

Nine local unit tests pass: input/answer isolation, policy boundaries, required
comparison failure behavior, malformed/unsafe response quarantine, value/order/
duplicate comparisons, interrupted generation resume/checksum rejection, and
the complete fake-teacher CPU flow through deferred thresholds and masked export,
accepting new medium-group reasoning longer than the previous 450-token cap,
and varying teacher-only system instructions while keeping student examples
user/assistant-only.

Seven real-server integration cases also pass on MySQL 8.4.13: different SQL with
equal results, unordered row equality, ordered-row disagreement, duplicate-row
disagreement, two empty results, NULL versus zero, and a missing-column error.
See [saved results](results/mysql-execution-check.json) and the
[Modal CPU check](https://modal.com/apps/ansh251/main/ap-8ZeK0FSTQ7RL7qb7EUe2lb).

The small fake-teacher fixture is a software check, not a real Qwen quality,
retention, throughput, or cost measurement. GPU generation has not been run.

## Explanation and limitations

Only the original source group controls agreement selection. New bins cannot
silently change that selection policy. Raw teacher bodies remain unchanged;
final export adds the newly selected budget wrapper and student instruction.
The integration check used CPU only; production Qwen inference and L4 memory fit
have not been tested. Result agreement on tiny fixtures, especially
empty/NULL results, does not establish semantic correctness.

## Next experiment

Run a bounded teacher pilot when requested; measure throughput, inspect examples
and length statistics. Run the full dataset, then choose new thresholds before
exporting any training-ready tokenized data. No existing SFT files are replaced.

## Length-guidance update

The initial unguided pilot app was stopped during image setup when the user
requested varied generation lengths. The source datasets have no saved
per-question system prompts. Prompt version 3 adds qualitative teacher-only
system instructions: brief for original low, moderate for medium, and detailed
for high, with no old token ceilings. New thresholds still await measured
student-token lengths. The replacement pilot uses a separate output name
`qwen-coder7b-length-pilot`; its production results are not yet measured here.

## Prompt-version-3 pilot: observed results

The replacement 100-task pilot completed on one L4. The teacher used the new
brief/moderate/detailed system instructions; student token counts use the frozen
32K tokenizer. No final budget thresholds or training-ready export were chosen.

| Original group | Generated responses | Median reasoning tokens | Range |
| --- | ---: | ---: | ---: |
| low | 43 | 41 | 15–72 |
| medium | 22 | 75 | 38–149 |
| high | 35 | 84 | 50–206 |

The retained training medians were 41 / 72.5 / 75 tokens respectively. Low is
shorter, but medium and high still overlap considerably. Their questions differ,
so this is a distribution check rather than a controlled causal test of styles.
The long tail is also affected by agreement filtering: the longest generated
reasoning had 206 student tokens, whereas the longest retained reasoning had 149.
Do not interpret a disagreement as proof that Qwen is wrong: the original SQL
can be wrong too.

| Original bucket | Generated | Retained | Result disagreements |
| --- | ---: | ---: | ---: |
| train/medium | 18 | 18 | 0 |
| train/high | 29 | 14 | 15 |
| val/medium | 4 | 1 | 3 |
| train/low | 39 | 39 | 0 |
| val/low | 4 | 4 | 0 |
| val/high | 6 | 5 | 1 |

Overall 81/100 were retained (71 train, 10 validation); 19 were dropped for
MySQL-result disagreement. All 100 outputs had complete parsable response
format. All 43 required pairs executed successfully: 24 matched and 19 differed.
Four accepted matches were weak evidence (one both-empty and three all-NULL).

Generation produced 10,660 teacher tokens in 62.56 seconds, approximately 170.4
output tokens/sec. The GPU phase including model loading was 199.06 seconds.
Model weights used 14.2488 GiB, with 5.04 GiB available for KV cache. These are
pilot observations, not a guarantee of full-dataset performance. At the pilot's
mean output length and throughput, 44,284 generations extrapolate to roughly
7.7 GPU hours, plus startup and CPU work; the true distribution may differ.

The next decision is whether this observed length range is adequate, or whether
to strengthen detailed-style guidance before a full run. Avoid forced padding.
Choose the final token thresholds only after measuring the full retained data;
the pilot's training quantiles (44 and 67) are provisional diagnostics, not
approved cutoffs. The full 44,284-task job has not been launched.

[Modal pilot](https://modal.com/apps/ansh251/main/ap-59583mz2BPYn8LnDAAdJkU).
Saved summaries and examples: [run](results/length-pilot-run.json),
[length distributions](results/length-pilot-generated-stats.json),
[actual teacher examples](results/length-pilot-examples.json).
The complete journal is in Volume `sqlgen-sft-data` at
`/sft/sft-prep-20261206-v1/qwen_teacher/qwen-coder7b-length-pilot/`.

## Final policy change before the full run

The user removed agreement filtering from original high TRAIN as well.
All training groups use new Qwen reasoning and SQL; all validation groups
still require matching MySQL results. Teacher prompts and length styles are unchanged.

Replaying the existing pilot retains 96/100: 86 train and 10 validation.
The four drops are validation disagreements (three original medium, one high).
This is a policy replay, not new generation. See
[replay](results/final-policy-pilot-replay.json).

The full run stops at length analysis with thresholds unset, before final export.

## Full run submitted under finalized policy

The full 44,284-task run is active on one L4. The first 64 generations were
committed successfully in 32.12 seconds. This is progress, not a completed
full-corpus result. The pipeline will compare validation pairs on CPU and then
measure retained token lengths; thresholds remain unset and no final export
was requested.

[Modal full run](https://modal.com/apps/ansh251/main/ap-e5EZeZMmpOwYxlEFm8Vck4)
and [submission metadata](results/full-run-submission.json).

## Full 200-sequence run: completed

All 44,284 responses were processed. The resumed run generated
42,876 new responses and reused 1,408 committed
responses. Average fresh-generation throughput was 882.8
teacher output tokens/sec; the GPU phase including model load took
94.4 minutes. CPU validation and
student-token analysis also completed.

Retained: 42,720 (39,659 training, 3,061 validation). Excluded:
1,564, comprising 1,283 result disagreements,
179 teacher MySQL execution errors,
78 SQL parse errors,
17 invalid single-read-only-query responses,
and 7 incomplete generations.
Training responses were not excluded for reference disagreement.

Retained reasoning lengths: 8–465
student tokens, median 67. Training-only p33/p66
cutoffs are 55 and
79; these are candidate thresholds,
not adopted settings. There is no final training-ready export: the user must
choose the new cutoffs before running --finalize.

Matching sparse fixtures remains weak evidence: 528 retained
validation matches were both empty and 230 were all-NULL.
These matches were kept under the requested policy; agreement is not a semantic
correctness certificate.

[Full results](results/full-c200-run.json).
[Modal run](https://modal.com/apps/ansh251/main/ap-eWRjtJxnITE5ospMlm85iq).
Volume output: `/sft/sft-prep-20261206-v1/qwen_teacher/qwen-coder7b-full-c200/`.

## Finalized SQL bins

The user delegated threshold selection. Training-only length quantiles support
**low 1–55, medium 56–79, high 80–512 reasoning tokens**. The first two cuts
produce almost equal training bins; 512 covers the observed maximum of 465.
Validation performance was not used to choose the cutoffs.

| Budget | Reasoning tokens | Train | Validation |
| --- | --- | ---: | ---: |
| Low | 1–55 | 13,341 | 1,343 |
| Medium | 56–79 | 13,208 | 973 |
| High | 80–512 | 13,110 | 745 |
| Total | | 39,659 | 3,061 |

All **42,720** retained responses were exported; no additional length/context
exclusions were needed. All rows passed independent checks of bucket assignment,
exact unchanged Qwen response body, new inference/training prompt equality,
assistant-only unshifted labels, EOS, checksums, unique source IDs and domain/
family separation. Eleven local tests also pass, including exact boundary cases.

Budget instructions now request at most 55, 79, or 512 reasoning tokens. The
assistant receives the corresponding new `<budget>` marker followed by the
unchanged teacher body. All tokens were rebuilt for the updated instructions.
Teacher system prompts remain generation-only; student examples have exactly
one user and one assistant turn. Teacher outputs were not regenerated.

This is a finalized SQL-only dataset. Existing zero/chat/abstention datasets
remain separate and are not silently relabeled by these SQL thresholds.

Modal workspace/environment: `ansh251/main`; Volume: `sqlgen-sft-data`.
Final mounted root:

```text
/vol/sft/sft-prep-20261206-v1/qwen_teacher/qwen-coder7b-full-c200/tokenized/
  manifest.json
  verification.json
  thresholds.json
  sql/train/{low,medium,high}/part-*.parquet
  sql/val/{low,medium,high}/part-*.parquet
  examples/sql/{train,val}/{low,medium,high}/examples.json
```

[Final manifest](results/final-tokenization-manifest.json),
[full-row verification](results/final-tokenization-verification.json),
and [CPU export run](https://modal.com/apps/ansh251/main/ap-VNmqFKXqdlfcdqU6ncyZKc).
No SFT training job was launched by this export.
