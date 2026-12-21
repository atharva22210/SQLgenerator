# Grouped reverse distillation with an original-SFT KL anchor

This comparison changes one objective term relative to
[grouped termination recovery](../grouped_reverse/README.md). The question is
whether a frozen original-SFT reference restrains reasoning-exit drift while
teacher-directed policy gradients improve SQL. This is an unmeasured hypothesis.

## Controlled protocol

Both control and KL pilots originate from the unchanged mixed-budget 50M SFT
checkpoint `qwen-filtered-high-token-share-8m-20261215-v1/latest.pt`. The KL variant
never initializes from the paused control or collapsed distillation checkpoints.
The reference is a frozen copy of that same original SFT model, using the same
custom BPE vocabulary. Qwen2.5-Coder-7B-Instruct is the existing frozen teacher.

Keep AdamW, peak LR 2e-5, clipping 1, temperature 1, no beams, and cap 1536.
The prompt mixture remains 5% abstention, and within SQL 15/25/25/35% zero/low/
medium/high. Each update uses two distinct prompts and four independently
sampled responses per prompt. All eight paths, including truncated ones, enter
the loss with equal trajectory weight.

Completed teacher-minus-student path rewards use the SAME frozen per-budget
statistics from 128 original-SFT TRAIN draws. Z-rewards clip to [-5,5]; truncations
get -6 without fabricated EOS. Advantages are detached and normalized only
within each four-response group using population std with floor .25.

## Added loss

For fixed sampled response prefixes h_it, compute the full native-vocabulary
categorical divergence `KL(student(.|h_it) || frozen_original_SFT(.|h_it))`.

```text
L_PG      = -mean_8(A_i * sum_response_logP_i)
L_failure =  mean_8(F_i * sum_response_logP_i)
L_KL      =  mean_8(sum_response_positions(full_vocabulary_conditional_KL))
L_total   = L_PG + 0.5 * L_failure + 0.02 * L_KL
```

The KL coefficient .02 is provisional and fixed, without a sweep. KL is a
direct differentiable loss outside rewards and group normalization. Reference
weights/logits are detached; student logits receive gradients. True EOS
positions are included. Prompt and padding positions are excluded. Capped
responses contribute conditional KL at their actual sampled response positions.
The binary failure term remains uncentered, including all-truncated groups.
There is no auxiliary hard-label CE/SFT loss.

This is exact categorical KL at the evaluated same-tokenizer prefixes. With
detached sampled prefixes it is a local regularization surrogate, not an exact
gradient of sequence-distribution KL. Qwen's canonical single-path score,
calibration, clipping, group normalization and failure loss also prevent calling
the overall method exact cross-tokenizer reverse KL.

## Accounting and monitoring

The unchanged schedule counts **rollout-associated student input tokens**:
`sum_8(prompt_length + actual_response_length)`. Separately log the two prompt
lengths counted once, generated tokens, and cumulative associated tokens.
Truncations count; calibration and diagnostics do not advance training LR.
The schedule warms for 60K associated tokens and retains its 2M-token horizon.
Do not call this a 250K prompt-only budget.

Retain per-path raw/calibrated rewards, group statistics/advantages, completion,
truncation, repetition, lengths, all-truncated groups, individual losses and raw
gradient norms. Add mean conditional KL/token, sequence-summed KL, weighted KL
loss and its actual accumulated gradient norm before clipping; also record
the policy-plus-failure gradient norm. Seven fixed TRAIN probes track reference
NLL/token and closing-thinking/SQL/EOS probabilities and free generation.

Held-out evaluation is unchanged: native export/parity, vLLM greedy and pass@4,
populated MySQL fixture comparison, format/length and reasoning quantiles,
abstention proxy/false abstention, and paired correctness transitions versus
original SFT. The existing frozen panel has zero/low/high SQL and zero/low
abstention; do not invent medium/OOD results. Seven TRAIN probes are not SQL
accuracy evidence. W&B is disabled; all logs are durable offline artifacts.

## Execution, resources and review

One L40S at a time for training, with 4 CPU cores and 24 GiB host RAM, in the
existing locked Python 3.13.15 training environment. The extra 50M frozen
reference and gradient diagnostics increase work/memory; the smoke run measures
actual cost rather than assuming the previous throughput remains unchanged.

```sh
modal run --detach --profile ansh251 --env main \
  -m SFT.distillation.grouped_reverse_kl.run::run \
  --label termination-recovery-kl002-20261220-v1
```

The durable coordinator resumes the paused no-KL control to 25 total updates,
then runs a two-update KL smoke and an independent original-SFT 25-update KL
pilot if checks pass. It evaluates both using the same frozen panel, then stops.
The pilot entrypoint stops there. The paired pilot evaluation was interrupted.
After review, only the KL checkpoint continued via `run::submit_screen`.
The separate `run::evaluate_screen` entrypoint scores the frozen panel.
See [Type D results](Takeaways.md) for the main benchmark and diagnostics.

New artifacts are isolated under:

```text
/vol/sft/distillation/grouped_reverse_kl/<label>/manifest.json
/vol/sft/distillation/grouped_reverse_kl/<label>/smoke-gate.json
/vol/sft/distillation/grouped_reverse_kl/<label>/results/comparison.json
/vol/sft/distillation/grouped_reverse_kl/<label>/results/{control,kl}/
/vol/sft/runs/grouped-<label>-{smoke,pilot}/latest.pt
/vol/sft/runs/grouped-<label>-{smoke,pilot}/history.jsonl
/vol/sft/runs/grouped-<label>-{smoke,pilot}/rollouts-000001.json
/vol/sft/runs/grouped-<label>-{smoke,pilot}/diagnostics-000025.json
```

Native checkpoints contain optimizer/sampler/RNG/counters/identity, preserving
in-phase resume. Prior code and checkpoints are retained. The KL reference
always reloads original weights and never updates on resume. This experiment
uses the existing TRAIN/calibration sources and validation fixtures only.
