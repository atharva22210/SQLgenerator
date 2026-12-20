# Grouped reverse distillation: reasoning termination recovery

This is a separate controlled experiment. Previous code, model weights,
calibration-free runs and failed checkpoints are preserved. No 250K screen or
full run is launched by this entrypoint.

## Question, prediction and controls

Can per-prompt relative advantages and an explicit completion-failure penalty
prevent the reasoning-exit regression of the earlier raw sequence-reward run?
The prediction is reduced reward variance and stronger completion behavior;
SQL improvement is an empirical question, not a smoke-test inference.

- Start each smoke/pilot independently from original
  `qwen-filtered-high-token-share-8m-20261215-v1/latest.pt`, 8,000,025 SFT tokens.
  The preparation guard rejects a different source run or token count.
- Frozen `Qwen/Qwen2.5-Coder-7B-Instruct`, revision
  `c03e6d358207e414f1eca0bb1891e29f1db0e242`; same semantic schema/question,
  native teacher template and existing teacher formatting instructions.
- Student sampling: temperature 1, full vocabulary, no top-p/top-k filtering,
  no beam search. Canonical teacher scoring and actual sampled student paths.
- AdamW peak LR 2e-5, betas (0.9, 0.95), matrix decay .01, no norm decay;
  gradient clipping at 1. No LR search, auxiliary CE, SFT loss or reference KL.
- Prompts: 5% overall abstention by prompt draws; within SQL, 15% zero,
  25% low, 25% medium, 35% high. Same high-TRAIN audit filter (7,454 accepted IDs).
- Exactly two DISTINCT eligible prompt IDs per update; four independent draws
  for each prompt. Identical sampled responses are allowed: independence does
  not mean forcing four different answers. All eight trajectories enter loss.

## Frozen TRAIN calibration

Before any updates, the original unchanged SFT model samples 32 TRAIN prompts
per budget (128 draws in total). The same prompt sampler supplies candidates;
budget stratification stops each bucket at 32, with SQL/abstention kind counts
recorded. Context-ineligible and duplicate calibration prompt IDs are excluded
before generation. No validation prompts or labels enter calibration.

Completed rewards are `teacher canonical logP - original student sampled-path
logP`, including each model's real EOS. A capped calibration draw is retained
in the journal but excluded from the completed-reward mean/std. At least 16
completed draws per budget are required; otherwise calibration fails explicitly.

Statistics are pooled **per thinking budget**, not per (kind,budget), following
the selected protocol. Population standard deviations are used. The frozen
scale has a numerical floor of 1e-6; no online moving mean/std is substituted.
The mean/std, completed/capped counts and kind composition are saved, hashed
into each phase identity, and reused identically by smoke and pilot.

For completed training responses:

```text
raw_reward = teacher_logP(text + true teacher EOS)
             - student_logP(original sampled IDs including true student EOS)
reward = clip((raw_reward - frozen_budget_mean) / max(frozen_budget_std, 1e-6), -5, 5)
```

For a response reaching the cap without EOS, `reward = -6`. There is no teacher
score for that incomplete text and no artificial EOS. The student tokenizer renders completed sampled IDs with cleanup disabled; malformed
UTF-8 bytes appear as visible replacement characters and are recorded. Original
IDs remain authoritative for policy likelihoods, with no retokenization. Teacher
scoring uses the canonical encoding of that rendered text. Nonfinite scores,
unscorable completed text, teacher context overflow and infrastructure failures propagate
as explicit scoring/runtime errors. They do not get relabeled as truncations.

## Per-prompt advantages and loss

For each four-rollout prompt group independently:

```text
A = stop_gradient((reward - group_mean) / max(population_group_std, 0.25))
F = 1 if capped without true EOS, else 0
L_PG = -mean_over_all_8(A * sum_response_token_logP)
L_failure = mean_over_all_8(F * sum_response_token_logP)
L_total = L_PG + 0.5 * L_failure
```

Every trajectory has weight 1/8 irrespective of response length or completion.
Gradient accumulation performs backward once per response, dividing by eight,
then clips and takes ONE optimizer step. The failure term is not centered or
normalized by prompt. An all-truncated group has A=0 but still has its failure
signal. Its positive derivative with respect to failed path logP makes gradient
descent reduce that path's probability. The numerical failure surrogate can be
negative; its gradient direction, not its sign as a scalar, defines the penalty.
The .5 coefficient is provisional and fixed for this pilot.

Likelihood sums score the original sampled response tokens only. True EOS is
already present for a completed response. A truncated response scores its actual
last sampled ordinary token without appending anything. Prompt/padding/control
positions unrelated to the response never enter the loss.

## Cap and token accounting

Total response cap is FIXED at 1,536 tokens for calibration, smoke and pilot.
Prompt+cap context guards remain active (student context 4,096, teacher's native
context). Two eligible prompts are selected before drawing groups, so context
exclusions cannot silently shrink an eight-rollout update. Repeated selection
failure is an error. No code branch raises the cap in response to failure.

Three counters are distinct:

1. `unique_prompt_tokens`: the two prompt lengths counted once within the update.
2. `generated_tokens`: all eight actual continuation lengths, including EOS
   when genuinely emitted, including capped paths.
3. `rollout_associated_input_tokens`: sum of prompt+response over all eight
   rollouts, equal to `4 * unique_prompt_tokens + generated_tokens`.

The LR schedule uses cumulative counter 3, including truncated trajectories.
It warms for 60K rollout-associated tokens and follows the original 2M-token
cosine horizon (floor 10% of peak). Calibration tokens do not advance training
LR. Smoke and pilot each begin at token zero with independent original-SFT
weights; the two smoke updates are not added to the 25-update pilot's counter.
The pilot is exactly 25 optimizer updates, not a 250K-token run.

## Monitoring and artifacts

Per-trajectory journals retain prompt/group IDs, original response IDs and masks,
completion flags, raw/calibrated rewards, group moments/advantages, likelihoods,
response lengths, token 8-gram repetition rate and prompt boundaries. The
repetition diagnostic is duplicated token-window fraction, not a semantic judge.

Per-update JSONL records completion/truncation counts by budget, all-truncated
groups, losses separately, raw gradient norm/clipping, timing, GPU peak memory
and all three token counters. Fixed original-SFT TRAIN reference prefixes are
scored before training and every five updates/final: reference NLL/token,
closing-thinking/closing-SQL and EOS probabilities. Seven fixed TRAIN free
probes (one for each SQL/abstention budget) are generated before and after each phase. These are behavior checks,
not held-out SQL accuracy.

Pilot evaluation uses the existing native export/parity checks, vLLM greedy
and sampled pass@4, and populated MySQL fixture judge on the same frozen panel
and initializer. It reports SQL execution, format/length, reasoning median/p90,
false abstention and abstention proxy, and paired correctness transitions.
The existing panel has zero/low/high SQL and zero/low abstention; medium is
monitored in training/prefix probes, but no medium SQL validation result is
invented from that panel. No independent OOD performance is claimed.

Mounted paths in `ansh251/main/sqlgen-sft-data`:

```text
/vol/sft/distillation/grouped_reverse/<label>/manifest.json
/vol/sft/distillation/grouped_reverse/<label>/calibration/{prompts,statistics}.json
/vol/sft/distillation/grouped_reverse/<label>/calibration/draws/0000.json
/vol/sft/distillation/grouped_reverse/<label>/smoke-gate.json
/vol/sft/runs/grouped-<label>-{smoke,pilot}/latest.pt
/vol/sft/runs/grouped-<label>-{smoke,pilot}/history.jsonl
/vol/sft/runs/grouped-<label>-{smoke,pilot}/rollouts-000001.json
/vol/sft/runs/grouped-<label>-{smoke,pilot}/diagnostics-{initial,000025}.json
/vol/sft/distillation/grouped_reverse/<label>/results/{results.json,metrics.csv,Takeaways.md}
```

Shared atomic native checkpoints preserve optimizer, sampler, token counters
and Python/Torch/CUDA RNG. Per-update CPU draw seeds depend on update number;
resuming a phase restores the same next prompt groups. The immutable calibration
journal makes original-SFT draws auditable and resumable without recalibration.

## Execution and review gate

```sh
modal run --detach --profile ansh251 --env main \
  -m SFT.distillation.grouped_reverse.run::run \
  --label termination-recovery-20261220-v1
```

The remote coordinator prepares/hashes sources, calibrates, runs two smoke
updates, checks finite losses/norms, eight trajectories and retained generation
format/length, then runs an INDEPENDENT original-SFT 25-update pilot only if
those checks pass. Teacher gradients are prohibited in the worker. It then
runs the existing paired evaluation and stops for user review. There is no
full-run entrypoint and no automatic 250K continuation.

One L40S is used sequentially for calibration/smoke/pilot; the existing vLLM
image uses its separate evaluation GPU. Expect several minutes for 128 original
rollouts plus scoring, then several minutes for the 200 pilot rollouts, with
additional evaluation time. Actual resource usage is measured; it is not yet a
validated runtime or cost guarantee. Hosted W&B is not required.

## Tests and interpretation

Tests cover frozen calibration, independent same-prompt draws, group isolation,
detached advantages, population variance/floor, mixed/all-truncated groups,
failure-loss gradient sign, real EOS boundaries, response-only sums, equal
weighting and integrated eight-path accumulation/token accounting. Existing
checkpoint/resume and native parity tests remain in the repository suite.

This is a calibrated, grouped, completion-penalized sequence surrogate. Canonical
cross-tokenizer scoring, clipping, group normalization, failure penalties and
finite caps prevent an exact reverse-KL claim. Smoke format preservation cannot
establish improved SQL accuracy. Report the pilot's paired held-out results and
limitations before requesting any larger training budget.

Calibration encountered a completed original-SFT draw with invalid UTF-8 byte
sequences. Before any statistics were frozen or model updates taken, scoring
was clarified to use ordinary tokenizer-decoded text while preserving sampled
IDs. A manifest revision records that implementation correction. Already saved
strictly valid calibration draws are reused only after verifying that their
rendered text is identical; no completed draw is mislabeled as truncation.
