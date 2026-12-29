# 1F · Does collecting answers incrementally slow down generation?

## Question and prediction

Would the extra Python work in streaming consume the roughly two seconds saved by overlapping verification? We expected an idle trainer to use memory but little compute.

## Controlled settings

[A10 comparison](https://modal.com/apps/rl-exp/main/ap-PdOZV8TZjF4mD0CNuhA8RQ) · [timing code](bench.py) · [local plots](../../../../artifacts/rl/1f/diagnostics/1798569211346923000/index.html). Both workers used SFT-1, 64 prompts × 8 samples, fixed per-prompt seeds, 64 concurrent sequences, 4,096 batched tokens, 1,536 answer cap, eager mode and a reset prefix cache before every call. One batch on prompt set 5 warmed each worker. The two measured sets are steps 3 and 4 of the 1F plan. We reversed their order for the resident comparison and reversed the three shared-process methods on set 4. No optimizer steps. A superseded launch failed during import and produced no timings.

## Measured results

Seconds until all 512 answers finished. Mean and sample SD across two prompt sets, not independent training seeds.

| Method | Set 3 | Set 4 | Mean ± SD | Longest answer on each set |
|---|---:|---:|---:|---|
| Original separate process | 28.54 | 33.49 | 31.01 ± 3.49 | 677, 1536 |
| Separate process plus resident actor and reference | 23.92 | 36.08 | 30.00 ± 8.60 | 362, 1536 |
| Shared process, batch API | 49.67 | 38.13 | 43.90 ± 8.16 | 496, 1536 |
| Shared process, streaming | 28.72 | 29.44 | 29.08 ± 0.51 | 315, 361 |
| Streaming with CPU scoring | 26.98 | 29.76 | 28.37 ± 1.96 | 381, 378 |

Remaining waits after overlapping verification were 0.38 and 0.46 seconds. Warm-up took 82.96 and 99.97 seconds respectively for the separate and shared processes.

## Explanation

Streaming with CPU scoring took 27.37 and 30.22 seconds including the wait. There is no consistent slowdown from the verifier. The earlier 24.40-second average was on different prompts. Even the original method averaged 31.01 seconds here. Keep overlap for the capped profile.

## Limitations

Generation timing includes collection of tokens. It excludes SQL work left after the final token. Sampling length changed with scheduling, even with the same seed. Both process modes ran on separate A10 allocations. Work associated with previously unseen sequence lengths may remain after warm-up. These results do not isolate kernel overhead, prove cold-start causality or establish a winner.

## Next experiment

Run ten consecutive updates with overlap retained. Track startup separately, response caps, total tokens, longest answers and the cost of any remaining work after generation.
