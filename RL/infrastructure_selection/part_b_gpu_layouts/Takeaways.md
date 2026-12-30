# 1G · How much time could a second GPU save?

**Question.** On one A10, the sampler waits while the learner updates the model. Is that wait large enough to justify renting another A10?

**Prediction.** Separating the models synchronously may free memory but still leaves one device waiting. Asynchronous training can hide learner work behind generation. Because generation already occupies most of the update, we expect a modest speedup and higher GPU usage per update.

## What we can infer from 1F

**Controlled settings.** We replayed updates 2–10 from the [completed 1F run](https://modal.com/apps/rl-exp/main/ap-bbjd02Rtr6ykV9HzUF5YMd). Each update used 64 new questions and eight answers per question. We left out the unusually slow first update. The [saved timing data](../../../artifacts/rl/1f/1798569796360399000/result.json) includes logging and two checkpoint events.

**Measured baseline.** One warm update averaged 34.65 seconds. Generation took 28.79 seconds and the verifier needed another 0.18 seconds after generation finished. That left about 5.68 seconds for training, weight refresh, logging and checkpoints combined. Even perfect overlap cannot eliminate the generation time.

**Local estimate.** The [timing replay](timing_replay.py) starts the next batch as soon as the learner starts its current update. It keeps each measured duration unchanged and charges no extra communication time. It includes the wait for the first batch and the final learner step. The synchronous estimate simply repeats the baseline schedule with two devices allocated.

| Schedule | Evidence | Seconds per update | GPU-seconds per update | Relative throughput |
|---|---|---:|---:|---:|
| One A10 | Measured in 1F | 34.65 | 34.65 | 1.00× |
| Two A10s, synchronous | Fixed-duration estimate | 34.65 | 69.30 | 1.00× |
| Two A10s, asynchronous | Fixed-duration estimate | 29.99 | 59.97 | 1.16× |

**Interpretation.** The replay saves about 4.66 seconds per update while consuming about 73% more GPU-seconds. At equal GPU prices, two continuously allocated A10s would need to finish in about 17.32 seconds per update to match the single A10's GPU cost. That is shorter than generation alone took in 1F. For two GPUs to win on GPU cost, generation itself would have to become substantially faster.

## Live results · 30 December 2026

**Decision.** Keep vLLM and the learner on one A10 with length-sorted microbatches of 16 for the hyperparameter search. Async was the fastest of these runs but saved only 1.48 seconds per warm update and cost about 76% more per update. Sync saved 0.50 seconds at about 81% higher cost.

**Controlled settings.** Each run started from SFT-1 and sampled eight answers for each of 640 distinct questions across ten updates. The two split runs used the same question plan, four answer caps, sampling seeds, four CPU verifier workers, learning rate and KL settings as 1F. They used microbatches of 32 and a newer verifier. Only scheduling changed between the two split runs. One run per layout, with no held-out evaluation.

| Layout | Warm seconds/update | Generated tokens/s across loop | Estimated warm US cents/update | Peak PyTorch allocation on learner (GiB) | Max lag |
|---|---:|---:|---:|---:|---:|
| One A10 | 34.65 | 1,538 | 1.50 | 8.47 | 0 |
| Two A10s, synchronous | 34.15 | 1,559 | 2.72 | 13.73 | 0 |
| Two A10s, asynchronous | 33.17 | 1,610 | 2.64 | 13.76 | 1 |

Warm time includes logging, step 5 save and restore, and the step 10 save. It covers batch 2 submission through the end of update 10. For async this includes the final learner step after generation ends. The first batch includes startup effects and is excluded from all warm rates.

| Mean stage seconds over batches 2–10 | Colocated | Sync | Async |
|---|---:|---:|---:|
| Generation | 28.79 | 28.47 | 29.51 |
| Remaining verifier wait | 0.18 | 0.29 | 0.29 |
| Training | 3.71 | 3.60 | 4.65 |
| Copy, check weights and clear cache | 0.013 | 0.021 | 0.089 |

### Why did sync finish half a second sooner despite the extra communication?

All three layouts used the [same vLLM initialization](../part_b_rl_profiling/exp_1f_colocated_rl/gpu.py) with engine multiprocessing disabled and the same streaming interface. The [split runner](gpu.py) gave vLLM a dedicated GPU. It still ran in the same Python process as the learner. The learner read the completed answers from host memory. Training time includes preparing those inputs.

We can account for the 0.50-second difference by subtracting the colocated timings from the synchronous timings. Negative values mean sync took less time. The differences below use the unrounded measurements.

| Stage | Sync minus colocated, seconds per warm update |
|---|---:|
| Generation | −0.327 |
| Training | −0.117 |
| Logging and checkpoint work | −0.171 |
| Waiting for the verifier | +0.111 |
| Transferring and checking weights and clearing the cache | +0.008 |
| **Total including small timing gaps** | **−0.496** |

The extra weight transfer did cost time, about **8 milliseconds** per update. Most of the observed lead came from generation. Both runs generated almost the same number of warm tokens (479,350 for sync and 479,732 for colocated), but their answer lengths and timings varied. On update 2 sync was 2.58 seconds slower. On update 8 it was 1.82 seconds faster. Across the seven warm updates without checkpoints, the average lead shrank to 0.27 seconds including logging.

A dedicated learner GPU let us increase the microbatch from 16 to 32. That could explain some of the small training difference. With one run per layout and several settings changing together, we cannot tell whether a dedicated GPU consistently improves generation speed. The observed 1.4% throughput gain is too small to justify the extra cost.

### Why did async save only another second?

Every layout generated **ten fresh batches of 512 answers** and trained on each batch once (μ = 1). Async overlapped two different batches. While the learner trained on batch 1, the sampler generated batch 2 using the same starting weights on 64 new questions. We refreshed weights after every update, waiting for the active generation to finish before installing them.

| Batch | Sync sampler version | Async sampler version | Learner version before training |
|---|---:|---:|---:|
| 1 | 0 | 0 | 0 |
| 2 | 1 | 0 | 1 |
| 3 | 2 | 1 | 2 |
| 10 | 9 | 8 | 9 |

All nine opportunities for overlap showed actual overlap. With the sync timings, overlapping 3.60 seconds of training with 28.47 seconds of generation could hide about 3.60 seconds of work per batch. Generation still had to finish. In the async run, generation itself averaged 1.05 seconds longer, logging took 0.61 seconds longer, and the final 12.48-second checkpoint had no subsequent generation to overlap. These intervals explain why the fixed-duration replay was optimistic. They cannot be added directly because some happened simultaneously. The measured saving was 0.99 seconds per update versus sync.

**Correctness and stability.** Both split runs trained on all 5,120 sampled answers, checked 123 tensors after each update and restored the step 5 model and optimizer exactly. The earlier 1F run withheld one group and trained on 5,112 answers. Sync always sampled from the current policy. Async used version 0 twice and then remained one update behind. Mean effective clipping over the warm batches was 0.0021% in sync and 0.0042% in async. Final sampled reference KL was 0.000292 and 0.000300 nats per token respectively. Those metrics show no large short-run disagreement. They cannot establish equal learning quality.

**Costs and timing caveats.** At [Modal list rates](https://modal.com/pricing), each GPU plus its share of host resources costs an estimated $0.00036292/s and the CPU verifier $0.00007016/s. Including CPU setup and GPU execution gives about $0.23 for 1F, $0.40 for sync and $0.38 for async. The two new jobs together cost an estimated $0.78 before queueing, idle billing and other platform overhead. CPU setup alone varied from 353 seconds for sync to 110 seconds for async. The async launcher lost its connection after the GPU completed. We recovered all ten rows from the volume and used the logged CPU setup time. Its client wall time is unavailable.

**Limitations and next experiment.** The workloads generated slightly different token counts and the timing differences are small compared with variation in individual batches. The cost difference is much larger. Use the single A10 for the [learning-rate and KL search](../../hyperparameter_search/README.md), evaluating the same held-out questions for every candidate. Revisit two GPUs if learner time grows substantially.

### Future experiment · Reusing answers

A different way to reduce generation cost would be to train twice on the same 512 answers (μ = 2). For ten optimizer updates that would require five fresh batches instead of ten. With illustrative timings of 29 seconds to generate and 3.5 seconds to train, the average would fall from 32.5 to 18 seconds per optimizer update before other overheads. **We did not run this experiment.**

The second step would see fewer fresh examples overall and use probabilities from an older policy. A future test should compare held-out SQL accuracy per dollar, policy movement and clipping against μ = 1. For the upcoming learning-rate and KL search, keep μ = 1 on one A10.

[Sync run](https://modal.com/apps/rl-exp/main/ap-k9M0lA2gsosRt1lG3WhySm) · [Async run](https://modal.com/apps/rl-exp/main/ap-5ARZRh3z9nUb1Klz0g8NOo) · [Local comparison dashboard](../../../artifacts/rl/1g/index.html) · [Aggregate measurements](../../../artifacts/rl/1g/comparison.json) · [Reproduction guide](README.md)
