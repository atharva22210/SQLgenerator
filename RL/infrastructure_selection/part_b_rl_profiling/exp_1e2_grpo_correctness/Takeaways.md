# 1E.2 · Can we train on the SQL answers that vLLM generated?

**Question.** Before timing a full training run, we needed to check the handoff between two programs. vLLM generated the answers and recorded how likely each token was. The PyTorch trainer used those probabilities and the MySQL scores to update the model. Did the two programs agree on the same tokens, and could we save and reload the resulting update?

**Prediction.** The trainer and its frozen reference started from the same supervised checkpoint (SFT-1), so they should give identical scores before training. The trainer and vLLM use different numerical implementations, so we expected their token probabilities to be close. After one step, only the trainable model should change.

**Controlled settings.** With seed 42, vLLM generated eight answers for each of 64 training questions. We saved those 512 answers, checked them against MySQL, and loaded them into a separate A10 training job. The trainer processed eight answers at a time, accumulating gradients across 64 microbatches before taking **one AdamW step** at a learning rate of 5e-7. We used neither packing nor length sorting.

**Measured results.** The first row describes the saved answers, all generated before the update. The 7.19 seconds cover training and the extra scoring pass. They exclude generation, verification and checkpoint I/O.

| Check | Result |
|---|---:|
| Correct before training | 191 / 512 |
| Mixed, all right, all wrong | 40, 3, 21 groups |
| Scored answer tokens / unpadded input positions | 53,100 / 91,852 |
| Format / budget adherence / parseable SQL | 99.22% / 89.26% / 90.04% |
| Truncations / MySQL 1525 corrections | 0 / 0 |
| Mean native/sampler ratio ± population SD | 1.000070 ± 0.016063 |
| Outside ±5% / outside [0.8, 1.2] / effective clips | 1,566 / 6 / 1 tokens |
| Reference KL before step / sampled update KL | 0 / 0.0000614 nats per token |
| Loss / gradient norm before clipping | −0.0000413 / 0.1643 |
| Parameter change L2 | 0.003114 |
| Update including diagnostic rescore / peak PyTorch allocation | 7.19 s / 2.32 GiB |
| Padding fraction | 12.11% |

**Where the learning signal came from.** GRPO compares each answer with the other seven answers to the same question. For 40 questions, some answers succeeded and others failed. Those groups gave the trainer a reason to favor one answer over another. For the remaining 24 questions, all eight rewards were identical, so their relative advantages were zero.

**Did the update work?** Yes. A trainer-to-sampler probability ratio of 1 means exact agreement on a sampled token. The mean was close to 1, with a spread similar to [Experiment 0](../../../vllm_rollout_correctness/Takeaways.md). Six tokens fell outside the clipping range. Only one changed the loss because clipping also depends on whether the answer did better or worse than its group.

The average loss was close to zero because positive and negative advantages can cancel. Their gradients still changed the model weights. The frozen reference stayed unchanged, and the saved model and optimizer tensors matched exactly after reload. We also checked 43 TensorBoard metrics and four plotted points against the saved log.

**Limitations.** We did not generate new answers after training. The 191 correct answers therefore tell us nothing about whether the update improved SQL accuracy. The separate jobs also left open whether both models would fit on one GPU.

**Next experiment.** [1E.3](../exp_1e3_trainer_efficiency/Takeaways.md) reused these exact answers and reset the model before each timing run. That let us compare microbatch sizes and padding without changing the training examples.

**Run record.** 29 Dec 2026 · [Protocol](README.md) · [Sampling and verification](https://modal.com/apps/rl-exp/main/ap-DrK9l5MmKl05zkOxzjx8wN) · [A10 trainer](https://modal.com/apps/rl-exp/main/ap-wCLYoVjInlVGUkOQXOSg90) · [Local dashboard](../../../../artifacts/rl/1e2/update-1798557060876817865/dashboard.html). The first sampler launch failed on a CPU dependency. Collection succeeded on retry despite a final log-stream timeout. We did not verify a billing total.
