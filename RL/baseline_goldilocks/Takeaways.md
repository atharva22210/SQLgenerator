# Original-SFT baseline and Goldilocks profile

Follow-up: [FailureDiagnosis.md](FailureDiagnosis.md) compares archived/new
prompts, caching off/on, greedy/sampled decoding and native 64-token predictions.
It points to input-domain/schema generalization rather than a sampling-only or
prefix-cache-only explanation. The original measurements below are preserved.

## Question

Does the starting SFT checkpoint generate enough mixed execution-reward groups
on our frozen RL dataset to support binary-reward GRPO? Does the existing
55:30:15 structural-difficulty mixture select a useful starting curriculum?

## Prediction

Before measurement: easier examples should have more correct rollouts, but
structural difficulty may be a poor proxy for this model's ability. Mixed
groups should provide a relative-reward signal; all-zero/all-one groups do not.

## Controlled settings

- Original checkpoint: `/vol/sft/runs/qwen-filtered-high-token-share-8m-20261215-v1/latest.pt`,
  trained through 8,000,025 input tokens. SHA256:
  `bc484093a142eb2ec6fcefff2766afcfbb746f593a1383cfc8730e64a508d4ff`.
- Frozen dataset `rl-mysql-20261226-v1/final-20261227-v1`, unchanged stored
  **zero-thinking** prompt IDs. This is not a low/medium/high reasoning sweep.
- Eligibility: deployed verifier capability plus existing context guards:
  2,265 eligible training records, 219 eligible validation records. The other
  503 training / 34 validation records remain in the frozen dataset unchanged.
- 256 training groups: 141 easy, 77 medium, 38 hard; uniform sampling with
  replacement inside each bin, seed 42. There are 227 unique training IDs;
  repeated IDs are separate independently sampled groups. All 219 eligible
  validation IDs are evaluated, without training-distribution weighting.
- Eight independent draws per group; temperature 1, top_p 1, top_k -1, no
  beams or forced diversity. Fixed 1,536-token response limit subject to context.
- Two independent A10 replicas, vLLM 0.11.0, BF16, FlexAttention, 64 active
  sequences, paged KV cache with 65,536 token slots per GPU, automatic prefix
  caching and chunked prefill. No optimizer or weight updates.
- Shared deployed MySQL verifier, four workers, 1-second query cap; binary
  execution match only. No length, format or JEV reward shaping.

## Measured results

**This checkpoint/configuration is not ready for binary-reward GRPO on this
pool: 255 of 256 training groups produced eight incorrect answers.**

### Training Goldilocks histogram

| Correct samples out of 8 | All train | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| 0 | 255 | 141 | 76 | 38 |
| 1 | 1 | 0 | 1 | 0 |
| 2 | 0 | 0 | 0 | 0 |
| 3 | 0 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 |
| 5 | 0 | 0 | 0 | 0 |
| 6 | 0 | 0 | 0 | 0 |
| 7 | 0 | 0 | 0 | 0 |
| 8 | 0 | 0 | 0 | 0 |

Mixed-reward groups: **1/256 = 0.3906%** overall; easy 0/141 = 0%,
medium 1/77 = 1.2987%, hard 0/38 = 0%. No all-correct groups.
Training sampled pass@1: 1/2,048 = 0.04883%; pass@8: 0.3906%.

### Validation

All 219 eligible groups and all 1,752 rollouts were scored; no unavailable
rewards or incomplete groups. Histogram: 218 groups with zero correct, one
group with one correct, no groups with 2–8 correct. Validation has 158 easy,
61 medium and **no eligible hard** records under the stored difficulty rubric.

| Validation difficulty | Groups | pass@1 | pass@4 | pass@8 |
|---|---:|---:|---:|---:|
| All eligible | 219 | 0.05708% | 0.22831% | 0.45662% |
| Easy | 158 | 0.07911% | 0.31646% | 0.63291% |
| Medium | 61 | 0% | 0% | 0% |
| Hard | 0 | N/A | N/A | N/A |

These are sample-based estimates `1-C(8-c,k)/C(8,k)`. pass@1 is the mean of
eight stochastic samples, not a separate greedy evaluation.

### Length, truncation and execution failures

| Metric | Training | Validation |
|---|---:|---:|
| Reasoning tokens median / p90 | 0 / 0 | 0 / 0 |
| Reasoning tokens mean | 0.997 | 0.795 |
| Response tokens median / p90 | 113.5 / 258 | 101 / 200 |
| Response tokens mean | 146.38 | 126.17 |
| Truncated responses | 11/2,048 (0.537%) | 7/1,752 (0.400%) |
| Verifier format compliance | 95.947% | 97.603% |

Only 28/3,800 responses contain thinking despite the zero-budget request.
Mean unique completions per eight-sample group: 7.998, so this is not a failure
to draw distinct stochastic paths. Format compliance is a diagnostic only,
not strict EOS/length adherence or a correctness reward.

Across both splits, execution statuses were 3,638 invalid, 156 unsafe, four
executed-but-mismatched and two matched. Most failures occurred before useful
execution: 3,454 SQLGlot parse errors; 119 missing-table MySQL errors; 22
duplicate-alias errors; 21 unknown-column errors; 18 MySQL syntax errors.
Other failures include missing/ambiguous SQL blocks and unauthorized database
references. Thus this is primarily a SQL validity/schema-grounding problem in
the measured configuration, not a predominance of subtle executed wrong answers.

### Performance and cache evidence

- Generated **520,847 tokens** over 3,800 samples.
- Measured GPU generation time summed across replicas: **678.88 seconds**;
  **767.21 generated tokens per active GPU-second**. Two equally busy replicas
  would provide about 1,534 tokens/s from this active-time measurement; that is
  a derived capacity figure, not a measured uninterrupted end-to-end rate.
- Recorded first-parity-to-finish interval across attempts: **1,237.85 seconds**,
  giving **420.77 tokens/s** including the parser-repair interruption, restarts,
  compilation, commits and verifier waiting. This is not a clean throughput run.
- Final normalized-response verifier calls, batches up to 128: median **190.89ms**,
  p95 **288.20ms**. Per-rollout verifier latency median **0.563ms**, p95 **22.82ms**;
  many malformed queries are rejected before native SQL execution.
- Both GPU workers passed native FP32 greedy parity and the repeated cached
  prefix parity check. Each repeated three-prompt check reported **304, 448,
  368 cached prompt tokens**, proving actual cache reuse. No uncached speed
  comparison was run, so no measured cache speedup is claimed.

## Explanation and implementation findings

Nearly every group has identical zero binary rewards, making centered group
advantages zero even though the text samples differ. Reweighting structural
difficulty alone is not supported as a fix: none of the 141 sampled easy groups
produced a correct response. The single medium success does not establish that
medium sampling is better. The profile demonstrates failure on these inputs;
it does not isolate the causal roles of checkpoint capability, prompt/domain
shift, temperature or inference. The four-token native parity checks are useful
but do not prove long-sequence distribution equivalence.

One malformed nested query exhausted SQLGlot's Python parser recursion depth
and aborted a remote batch. A narrow tested guard now rejects such SQL with
`sql_parser_recursion_limit`, reward zero, rather than aborting unrelated
rollouts. No SQL safety restrictions were relaxed. Completed batches were reused
on resume; the measured final profile includes that failed query.

The final CPU-only rescore follows the historical SFT judge: remove the actual
terminal EOS token ID from answer text while preserving raw token IDs and
`response_with_eos`. This fixes format diagnostics and bare-query parsing;
it does not regenerate or modify SQL answers. Raw shard batches remain preserved.
The final `rollouts.jsonl` and `metrics.json` are the authoritative scored output.

## Limitations

One seed, 256 training draws with replacement, 227 unique training IDs, eight
samples each and very few successes cannot determine an optimal curriculum.
Pass@k is conditional on the current verifier-eligible pool; validation contains
no eligible hard records. Populated-fixture equality is an execution proxy,
not a universal proof of semantic equivalence. The test does not establish
that cached inference caused or solved the low accuracy.

## Recommendation and next experiment

**Do not start a full binary-execution GRPO run from this configuration.** Keep
the frozen 55:30:15 manifest unchanged for now; simply increasing easy or hard
shares is not justified by these observations. First verify long-output native
versus vLLM behavior, inspect checkpoint/prompt compatibility, and compare a
small greedy/lower-temperature diagnostic. If inference is sound, establish
competence on a simpler target-domain curriculum or stronger starting checkpoint
before repeating this same profile. Any later curriculum should be informed by
measured mixed-group yield, not only structural SQL labels. No follow-up training,
dataset filtering or sampling-policy changes were launched by this experiment.

Local tests: 12 focused verifier/profiling tests passed, including real deeply
nested parser input, pass@k estimates, sampling with replacement and unavailable
reward handling. Both GPU native/cached parity checks passed. Final run:
https://modal.com/apps/rl-exp/main/ap-2GmnZYwzCDLoN37fMYpQyC

Persistent artifacts on `sqlgen-sft-data`:
`/rl_experiments/baseline-goldilocks-20261227-v1/`.
Local copies: `results/metrics.json`, `results/rollouts.jsonl`,
`results/shard-{0,1}/{parity.json,summary.json}`.
