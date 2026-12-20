# Cross-tokenizer sequence-level distillation

Implementation of the supplied complete-text likelihood plan for the **custom
50M SFT student and Qwen Coder 7B teacher**, with one shared skeleton and one
locked learning rate. This is implemented and CPU-tested; no training result
or GPU throughput improvement is claimed. Start from the original mixed-budget
SFT checkpoint, never the collapsed GOLD checkpoint.

## Current selection: one path, no beam search

The user removed tokenization beams on December 19 after measuring the mode-C
smoke cost. **Mode A is now the default**, with K=1 and beam width=1; search is
disabled, not reduced to a greedy width-one beam. Reverse uses Qwen's canonical
encoding and the student's original sampled path. Canonical student likelihood
may also be calculated as a diagnostic, but no paths are summed in the loss.
The old mode-C job was stopped. The replacement starts independently from the
original mixed-budget SFT checkpoint; AdamW peak LR remains 2e-5.

The optional B/C search code is retained for reproducibility of the measured
beam smoke; it is not used by the replacement run.

## Question and comparison

Can distillation improve SQL execution without comparing vocabulary entries
that represent different text events? Both arms condition on the same semantic
question/schema and optimize complete responses. Tokenization paths represent
alternative encodings of **one fixed answer**, not alternative answers.

| Arm | Response generation | Student training objective |
|---|---|---|
| Off-policy forward | Frozen Qwen samples a fresh answer | Negative student text log-mass of that answer |
| On-policy reverse | Current student samples a fresh answer | Detached sequence log-ratio reward times actual sampled student path log-probability |

Forward teacher rollouts are generated online for implementation simplicity,
but are off-policy with respect to the student. Each arm starts independently
from `qwen-filtered-high-token-share-8m-20261215-v1/latest.pt`.
Teacher revision: `c03e6d358207e414f1eca0bb1891e29f1db0e242`.

## One learning rate, selected from existing experiments

**AdamW peak LR = 2e-5**, betas (0.9, 0.95), matrix weight decay 0.01,
no norm decay, gradient clipping at 1, 3% update-based warmup and cosine decay
to 10% of peak. Both arms use this same rate. There is no LR sweep or LR CLI
argument. Changing the LR is rejected by this experiment's configuration.

Evidence informing the choice:

| Existing experiment | Recipe and result | Implication |
|---|---|---|
| [Qwen shared-tokenizer distillation](../qwen_off_policy_forward_kl/FullSeries.md) | AdamW 2e-5; main execution 2,111/3,061 initially, 2,563 off-policy, 2,673 after either on-policy direction | Strong measured distillation results at this AdamW rate |
| [Native 50M verified-response CE](../self_distillation/FixedCrossEntropyTakeaways.md) | Muon 3e-4 plus companion AdamW 3e-5; 61.06% → 63.38% main SQL | Best measured native improvement used a different optimizer and objective |
| [Native fixed forward KL](../self_distillation/FixedForwardTakeaways.md) | Same native recipe; 61.06% → 57.46% main SQL | Success is sensitive to supervision, not explained by LR alone |
| [Native cross-tokenizer GOLD](../off_policy_kd/Takeaways.md) | Muon 1e-3; response collapse, 0% SQL | Do not reuse this failed objective or regard finite gradients as evidence of quality |

This is an evidence-informed starting rate, **not a demonstrated best LR for
50M policy gradients**. The Qwen result does not transfer as a guarantee to a
different model and sequence-summed objective. Matching the optimizer matters:
AdamW and Muon LR magnitudes are not directly comparable.

## Complete-text probability estimator

`VocabularyIndex` builds a cached trie from the tokenizer's ByteLevel byte
alphabet. It retains whitespace, punctuation and split UTF-8 bytes exactly.
Ordinary non-text controls are excluded from search; the native response tags
`<think>`, `</think>`, `<sql>`, `</sql>` remain literal text candidates despite
being registered as special tokens. EOS is always a separate terminal event.
Unsupported byte representations or changed canonical bytes are rejected.

`estimate_text_log_probability` searches tokenization paths whose bytes exactly
match the target. Optional beam settings: **top K=3, beam width=16**; current mode A disables search. Each state has its own
token history; equal byte offsets never imply identical causal state. Model
probabilities use the full vocabulary softmax. Candidate restrictions prune
search only; they never renormalize probabilities over allowed tokens.
Completed paths include their own termination probability before ranking.
Canonical encoding and the actual source sample are scored explicitly and
deduplicated with discovered paths. Required paths may fall outside final top K;
their likelihoods are still retained for diagnostics and reverse policy loss.

The returned value is `logsumexp` over selected path log probabilities. There
is no averaging and no token/byte length normalization. Search with K=1 is
explicitly different from canonical-only scoring. K=1/3/5 diagnostics are
supported, without an automatic sweep. Beam pruning is approximate and may
miss globally higher-probability paths.

HF teacher scoring uses a bounded prefix KV cache. Branch extension deep-copies
the cached state to prevent sibling mutation. Native student beam scoring
batches equal-length full histories, reusing the native encoder/readout without
constructing prompt-by-vocabulary logits. Teacher beam states are processed
sequentially to bound memory; this implementation prioritizes correctness over
maximum beam throughput. Differentiable response scoring projects head logits
in chunks of 64 positions. Caches are cleared between responses and updates.

## Objectives and modes

Let `mT(y)` and `mS(y)` be the retained teacher and student path masses.

**Optional beam-based reverse arm (mode C):**

```text
y ~ current student, temperature=1, top_p=1, no top-k restriction
reward = stop_gradient(log mT(y) - log mS(y))
loss = -mean(reward * log P_student(original sampled IDs, including EOS))
```

The sampled student IDs are never replaced by canonical retokenization in the
gradient term. Teacher, search selection and mass estimates are detached.
One fresh batch supports exactly one update; no stale rollout optimization.

**Optional beam-based forward arm (mode C):**

```text
y ~ frozen teacher, temperature=1, top_p=1, no top-k restriction
loss = -mean(logsumexp(student log P(path + EOS) for retained paths of y))
```

Gradients flow through every retained student path. Teacher entropy/log-mass is
constant with respect to student parameters, so it is a diagnostic rather than
an extra gradient term. This is truncated text-mass maximum likelihood on
teacher draws. It is not a policy-gradient loss weighted by teacher/student
log-ratio and is not CE on just one canonical tokenization.

| Mode | Reverse arm | Forward arm |
|---|---|---|
| A (current default) | Teacher canonical / student actual sampled path | Teacher actual sampled path / student canonical |
| B | Teacher top K / student actual sampled path | Teacher top K / student canonical |
| C (optional, stopped) | Both top K; gradient through actual student sample | Both top K; gradient through retained student mass |

Modes A/B mix path and text probabilities and are baselines, not exact
text-distribution KL. Even mode C uses a truncated, model-dependent approximation.
We do **not** claim exact reverse/forward KL or an unbiased gradient of the
fully marginalized objective. The source draw distribution is the original
model distribution; only beam exploration is constrained.

## Shared data, boundaries and stability

TRAIN prompts: 95% SQL / 5% abstention **by prompt presentations**, not tokens. Overall
expected shares are 14.25% zero SQL, 23.75% low SQL, 23.75% medium SQL,
33.25% high SQL and 5% abstention.
Within SQL, budget shares are **15% zero / 25% low / 25% medium / 35% high**,
selected by deterministic presentation deficits. This gives 3/5/5/7 SQL draws
per 20 selections. High retains the same
7,454 accepted source IDs as the initializer's audit. Abstention draws include
zero/low/medium. This is a new four-budget comparison; it does not silently
reuse GOLD's 85/15 high/old token mixture.

Student input uses the published native `User` / `Assistant` rendering.
Qwen uses its native template with the established shared-format SQL examples;
abstention uses the existing missing-context instruction instead of forcing
SQL. The target query never enters either conditioning prompt. Teacher prompt
instructions and data/initializer hashes are saved in the manifest.

Defaults: 4 prompts/update, 1 response/prompt, 512 response tokens, 100 updates,
seed 42. Each accepted response has equal sequence weight, not equal token
weight. Source input-token counts are logged separately and differ across
teacher/student tokenizers; equal updates are not an equal-compute claim.

Completed responses include their real EOS in likelihoods. Capped responses
are excluded; **no artificial EOS is appended**. Malformed UTF-8, non-text
controls, canonical byte changes and context violations are logged/excluded.
This censoring can bias the training distribution. An entirely invalid batch
writes `failed-update.json` and stops without an optimizer step.

Dropout stays disabled throughout, including differentiable scoring. Optional
leave-one-out baselines require multiple independent draws of the same prompt;
an incomplete prompt group is excluded instead of using a single own reward.
Reward clipping, same-batch normalization and auxiliary reference CE are
configurable but **off by default**. These options change the estimator and
are recorded in the configuration. Auxiliary CE, if enabled, is assistant-token
averaged and includes EOS. No token-level KL, GOLD mapping, sorted L1,
MiniLLM decomposition, reward-to-go or teacher-mixed sampling is implemented.

## Finalized token-budget screen

The approved primary run is single-path on-policy reverse KL on one L40S,
with AdamW peak LR 2e-5. Its full schedule counts **2M additional student input
tokens**, with 60K-token warmup (3%) and cosine decay to 2e-6. It stops for
review at **250K tokens**, with the same 35% high / 15% zero / 25% low / 25%
medium mix within SQL, and 5% abstention by all prompt presentations.

```sh
modal run --detach --profile ansh251 --env main \
  -m SFT.distillation.sequence_level.run::run \
  --label text-reverse-single-high35-2m-20261219-v1 \
  --direction reverse --mode A --num-paths 1 --beam-width 1 \
  --action screen --total-tokens 2000000 --stop-tokens 250000
```

This uses a durable remote coordinator: prepare → train → vLLM/MySQL evaluation
(including pass@4). It does not continue beyond 250K automatically. Each response
is consumed whole, so the final batch may slightly overshoot the requested token
stop. The actual count is recorded in the checkpoint and evaluation identity.
The token schedule is set from that batch's actual cumulative source input count
before the optimizer step. `updates=100` is ignored when a positive total token
budget is selected; it remains only for the older update-bounded pilot mode.

Each token stop has an immutable snapshot and a separate evaluation/report name.
Resume restores sampler, optimizer and RNG state without resetting warmup. The
screen's 250K snapshot remains available even after a later 2M continuation.
The earlier 100-update pilot used a different schedule and supplies no weights
to this screen. Estimated training time is 40–45 minutes from pilot throughput;
evaluation adds time. No gain is claimed before the saved results are scored.

## Files and execution

| File | Responsibility |
|---|---|
| `config.py` | Locked LR, modes, search/rollout budgets and optional stabilizers |
| `paths.py` | Byte trie, required paths, EOS-aware search and log-mass |
| `models.py` | Native/HF probability scoring, independent KV branches |
| `objectives.py` | Original source sampling and correct direction-specific objectives |
| `train.py` | Shared prompt sampler, fresh updates, diagnostics and exact resume |
| `run.py` | Explicit Modal CPU preparation, L40S train/smoke and vLLM evaluation |
| `report.py` | Existing paired SQL/behavior metrics and true execution pass@4 |

From the repository root, in the existing project Python environment:

```sh
# Separate two-update numerical and free-generation smoke runs. These have
# independent suffixed labels; they never become the main run's checkpoint.
modal run --profile ansh251 --env main \
  -m SFT.distillation.sequence_level.run::run \
  --label text-reverse-single-01 --direction reverse --mode A --action smoke
modal run --profile ansh251 --env main \
  -m SFT.distillation.sequence_level.run::run \
  --label text-forward-single-01 --direction forward --mode A --action smoke

# Main arms, each from the original SFT initializer; no LR sweep.
modal run --profile ansh251 --env main \
  -m SFT.distillation.sequence_level.run::run \
  --label text-reverse-single-01 --direction reverse --mode A --action train
modal run --profile ansh251 --env main \
  -m SFT.distillation.sequence_level.run::run \
  --label text-forward-single-01 --direction forward --mode A --action train

# Existing native export → vLLM greedy + four sampled candidates → MySQL.
modal run --profile ansh251 --env main \
  -m SFT.distillation.sequence_level.run::run \
  --label text-reverse-single-01 --direction reverse --mode A --action evaluate
```

CPU preparation pins/cache-downloads teacher weights before GPU allocation.
Training uses one L40S and existing locked training dependencies. No additional
library or W&B subscription is needed. Teacher plus KV beam memory and latency
must be measured in the smoke run; search can be much more expensive than
canonical scoring. No GPU feasibility/time/cost number is yet measured.

Checkpoint model/optimizer/sampler/RNG states use the shared atomic writer.
Per-update draw seeds depend on completed update; resume restores prompt order
and trims histories past the saved checkpoint. Fresh-rollout IDs, response
masks, prompt lengths and termination flags are saved per update. Configuration
changes require a new label. Paired free-generation TRAIN probes are saved
before and after training; these are collapse checks, not held-out accuracy.

Mounted paths on `ansh251/main/sqlgen-sft-data`:

```text
/vol/sft/distillation/sequence_level/<label>/manifest.json
/vol/sft/runs/sequence-<label>/latest.pt
/vol/sft/runs/sequence-<label>/history.jsonl
/vol/sft/runs/sequence-<label>/rollouts-000001.json
/vol/sft/runs/sequence-<label>/generation-{initial,final}.json
/vol/sft/distillation/sequence_level/<label>/results/{results.json,metrics.csv,Takeaways.md}
```

## Measurements and limitations

Training journals retain surrogate loss, approximate sequence log-ratio,
reward mean/std, canonical/marginal/path log likelihoods, marginal gains,
retained/discovered path counts, noncanonical sample frequency, reward-sign
changes, response token/byte lengths, truncation/EOS and invalid reasons,
gradient norms, memory, and rollout/scoring/optimizer timings. A sample's
original student likelihood is scored independently even when absent from top K.

Evaluation reuses the frozen 2,328-prompt panel and initializer: SQL execution
accuracy, format/length adherence, reasoning median/p90, abstention proxy/false
abstention, paired correct→wrong/wrong→correct, and SQL pass@4. The default panel
contains zero/low/high SQL and zero/low abstention, **not medium or a separately
held-out OOD benchmark**. No medium/OOD result is fabricated from it. The existing
MySQL journals also retain runnable-query validity. Native export verifies
PyTorch/vLLM prediction parity before scoring.

Validation: 359 repository tests completed successfully (one CUDA-only skip),
including 16 focused tests for these objectives and reports. Modal entrypoints
import without function-name collisions.

The single-path replacement is being smoke-tested. Review smoke generation,
valid-response rate, search cost and held-out execution before extending them.

## Authorized cap-only continuation

The active continuation uses `--max-new-tokens 1536` and
`--resume-from text-reverse-single-high35-2m-20261219-v1` with the new label
`text-reverse-single-high35-2m-cap1536-20261220-v1`. This explicit fork preserves
191,493 input tokens / 195 updates and optimizer/sampler/RNG states while
changing only the response cap. `resume-provenance.json` records the parent
checkpoint checksum and change. It continues toward the same 250K stop on
the unchanged 2M schedule, then evaluates automatically.
