# Sequence-level cross-tokenizer distillation

## Approved mixture update: high 35%, zero 15%

Within SQL prompts, the user selected 35% high, 15% zero, 25% low and 25% medium.
Abstention remains 5% of all prompt draws. The sampler uses deterministic budget
deficits, giving 3/5/5/7 zero/low/medium/high selections per 20 SQL prompts.
This changes presentation counts, not token shares. Sampler recipe/counters are
checkpointed and old equal-share sampler checkpoints are rejected on resume.

The approved replacement label is `text-reverse-single-high35-20261219-v1`.
It starts from the unchanged original SFT checkpoint, with one-path mode A,
AdamW peak LR 2e-5 and the same rollout settings. The earlier equal-share
single-path run was stopped pending approval and is retained as a separate
historical attempt. No quality gain is assumed from upweighting high prompts;
check zero-budget retention alongside high SQL accuracy.

The weighted smoke completed 2 updates / 1,725 source input tokens; all 8
sampled responses were scorable without truncation, and all 4 final probes
(high SQL, low SQL, medium SQL, medium abstention) met format and length.
Updates took 6.32 and 5.98 seconds. Peak allocated memory was 15.32 GiB;
raw gradient norms 75,803 and 56,689 were clipped at 1. This is a numerical
and generation check, not SQL execution evaluation. The approved 100-update
weighted run is now being submitted from the original SFT checkpoint.

[Weighted smoke app](https://modal.com/apps/ansh251/main/ap-O0h3t02WNAF7hmzkTp72Dn) ·
[Weighted smoke measurements](validation/reverse-high35-smoke.json)

Validation after main synchronization: 362 tests completed successfully,
with one CUDA-only skip, including 18 sequence-level tests.

## Previous run selection

The user requested removing beams. The mode-C main app
`ap-U703J9EZldVvygJz2xoh5U` was stopped. The replacement is
`text-reverse-single-20261219-v1`, mode A with search disabled (K=1, width=1).
It starts from the original SFT checkpoint with the same AdamW peak LR 2e-5.
The measured mode-C records below remain historical evidence, not results of
this replacement. The single-path smoke completed 2 updates / 1,533 source input tokens, with all
8 sampled responses completed and scorable. Updates took 6.02 and 6.19 seconds,
versus 182.0 and 267.9 seconds for the historical beam smoke. All 4 final free
TRAIN probes still met format and length. Peak allocated memory was 15.27 GiB.
Raw gradient norms remained large and were clipped at 1; retained probe behavior
is not a held-out accuracy result. The independent 100-update single-path main
run is being started. Two-update timing extrapolates to about 10 minutes of
training, with uncertainty from later response lengths and additional overhead.

[Single-path smoke](https://modal.com/apps/ansh251/main/ap-yHTw7MsHbOTeXUH48LfSbC) ·
[Single-path measurements](validation/reverse-single-smoke-results.json)

## Finalized 250K-token screen

Approved label: `text-reverse-single-high35-2m-20261219-v1`. The new run starts
from the original SFT initializer, with a fixed 2M-input-token LR horizon,
60K-token warmup, peak AdamW LR 2e-5, and a 250K review stop. The no-beam method,
weighted prompt sampler, teacher and clipping are unchanged. A remote
coordinator will evaluate the immutable stop on the frozen panel and compute
SQL pass@4. Continuation beyond the review stop is not automatic.

Token-stop/schedule/resume tests passed; 364 repository tests completed
successfully with one CUDA-only skip. Training and validation results for this
screen are pending. [Live run](https://modal.com/apps/ansh251/main/ap-FPr0ZII493zOf3rQO840Ml) ·
[Submission evidence](validation/250k-submission.json). A high-budget probe in the earlier 100-update pilot hit
the output cap, while three other probes retained format/length. That warning
is preserved; probe behavior is not a held-out execution result.

## Question

Can teacher-generated forward training and student-generated reverse training
transfer Qwen supervision to the custom 50M student without GOLD token mapping?

## Prediction

Complete-text likelihoods avoid comparing differently named continuation
events. Top-three tokenization search may reduce path-choice artifacts, but
can be expensive and remains approximate. Improvement is unmeasured.

## Controlled settings

Both arms use the original mixed-budget SFT initializer, pinned Qwen Coder 7B,
unchanged tokenizers, identical TRAIN prompt sampler and evaluation panel.
Primary mode C uses K=3/beam=16, unfiltered temperature-1 rollouts, true EOS,
and zero auxiliary CE. AdamW peak LR is fixed at 2e-5 for both arms, with no
sweep. See [implementation and LR evidence](README.md).

## Measured results

Implementation tests only: **359 repository tests ran successfully, with one
CUDA-only skip**, including 16 focused sequence-level tests. Tests use exhaustive tiny tokenization paths, independent HF
cache branches, native response-only likelihoods and both student update arms.

### Reverse-arm smoke launch, December 19

Modal billing access is restored: CPU preparation and Qwen loading on one L40S
succeeded. The mode-C two-update reverse smoke is running as
`text-reverse-c-20261219-v1-smoke`. Its four initial free-generation TRAIN probes
all completed with valid format and length, both before and after two updates.
They cover zero, low and medium; they do not establish held-out SQL accuracy.
All eight sampled training responses completed and were scorable. The smoke
processed 1,682 source input tokens. Peak allocated memory was 16.13 GiB;
updates took 182.0 and 267.9 seconds. Raw gradient norms were 60,568 and 32,174,
both clipped at 1. The raw sequence rewards were noisy: one abstention response
had reward -474.39. Finite diagnostics and four retained probes justify starting
the bounded comparison, not claiming quality or long-run stability.

The independent [100-update reverse run](https://modal.com/apps/ansh251/main/ap-U703J9EZldVvygJz2xoh5U) was submitted from the original
SFT initializer with unchanged LR/method settings. Extrapolating the two smoke
updates suggests roughly 6.25 hours for 100 updates; response lengths can change
this substantially. The GPU function timeout was increased to 24 hours so the
four-hour infrastructure limit does not prematurely stop that run.

[Live Modal smoke](https://modal.com/apps/ansh251/main/ap-exUhPzGLV3ABGNnkru5N1c) ·
[Submission evidence](validation/reverse-smoke-submission.json) ·
[Measured smoke history](validation/reverse-smoke-results.json)

## Explanation

Forward differentiates the student logsumexp over retained tokenization paths
on teacher-generated responses. Reverse detaches the approximate text log-ratio
and differentiates only the original sampled student path probability. Neither
compares teacher/student token IDs or vocabulary vectors.

## Limitations

Beam search truncation and response censoring prevent exact full-text KL claims.
One LR is transferred from prior distillation evidence; it has not been tuned
or established best for this new objective. GPU fit, latency, rollout quality,
SQL improvement and behavior preservation remain unmeasured. The default frozen
evaluation panel has no medium-budget SQL or independent OOD set.

## Next experiment

Run separate two-update smoke configurations, inspect saved before/after free
generation and validity/cost, then run the matched 100-update primary C arms.
Use the existing vLLM/MySQL scorer and compare each with the unchanged initializer.

## Resume with a 1,536-token response cap

The initial 250K screen stopped at update 195 / 191,493 input tokens when all
four responses in the following batch reached the 512-token cap without EOS.
Its completed-update history had 42 truncated responses out of 780 attempts.
This is not a SQL accuracy measurement; the validation stage did not run.

The user authorized increasing the total response cap to 1,536 and resuming
from that checkpoint. Replacement label:
`text-reverse-single-high35-2m-cap1536-20261220-v1`. Only `max_new_tokens` changes.
A CPU migration checks that all other manifest fields are identical, keeps the
source weights immutable, preserves optimizer/sampler/Python/Torch/CUDA RNG
state, carries history and fixed probes, and records the source checksum.
Sampling resumes with the next uncompleted update; warmup does not restart.
The 250K stop, 2M schedule, peak LR, no-beam method, and prompt shares remain
unchanged. Larger output caps can increase runtime and do not fix repetition.

Validation: 365 repository tests completed successfully, one CUDA-only skip.
The cap-only migration test verifies preserved progress and refuses LR changes.
[Resumed run](https://modal.com/apps/ansh251/main/ap-Zv5mgPEvdMtPxPv9FRbKJE) completed
update 196 at 196,835 input tokens, LR 1.97799e-5. The first resumed batch had
one completed response and three capped responses even at the larger limit;
the cap change has not eliminated the completion problem. Final training and
execution evaluation results remain pending. See
[resume submission](validation/resume-cap1536-submission.json).

## User-authorized 3,072-token continuation

The 1,536-cap continuation stopped after update 202 / 226,204 input tokens;
all four responses in the next batch hit its cap. The user requested another
cap increase. The new run uses a 3,072-token total response cap, with the same
context guards, and resumes model/optimizer/sampler/RNG state at update 202.
The parent remains preserved. The 250K stop, 2M LR schedule and other settings
are unchanged. This cap increase is not evidence that the completion problem
is fixed.

[3,072-cap run](https://modal.com/apps/ansh251/main/ap-qZjsiDg8vtKHArMJUhC2v8) ·
[Submission](validation/resume-cap3072-submission.json). Results pending.

## Failure investigation: reasoning exits and unstable sequence updates

### Question

Why did the 250K screen produce repetition, and was the output cap the cause?
Training and evaluation were left unchanged during this investigation. The
checks below use saved histories, raw probes and CPU-only checkpoint scoring.

### Measured evidence

A four-example fixed-prefix CPU FP32 comparison scored the same published
TRAIN reference responses under the original and final 257,797-token weights.
These are diagnostic examples selected before training, not an independent
validation sample or a reconstruction of every causal parameter update.

| Fixed reference prefix | Original P(end thinking) | Trained P(end thinking) |
|---|---:|---:|
| High SQL | 82.43% | 0.56% |
| Medium SQL | 98.25% | 3.71% |
| Low SQL | 99.96% | 98.55% |
| Medium abstention | 99.85% | 98.62% |

On these same complete reference answers, EOS probability remained above
99.9% for every trained example. All four reference NLL/token values worsened.
The free-generation traces show repeated phrases/table names INSIDE thinking.
The student therefore need not have forgotten EOS: it often does not reach the
appropriate closing-thinking/SQL/EOS prefix in the first place.

[CPU diagnostic](https://modal.com/apps/ansh251/main/ap-PdTYJZ1kJg3L71hRhYtpQE) ·
[Fixed-prefix probabilities and first-update gradient terms](validation/termination-diagnostic.json)

| Training window | Truncated / attempted responses |
|---|---:|
| Updates 1–25 | 0 / 100 |
| Updates 126–175 | 12 / 200 |
| Updates 176–195 | 26 / 80 |
| Updates 196–202, cap 1536 | 19 / 28 |
| Updates 203–206, cap 3072 | 8 / 16 |

The final windows also include one context-ineligible prompt; they do not all
share the same cap and are not a controlled cap comparison. Every one of the
206 completed updates had a negative mean reward and a raw gradient norm above
1, so every update was clipped. In the first update, the abstention reward was
-447.72 versus -50.58, -11.97 and -64.54 for the three SQL responses. It supplied
77.9% of the sum of absolute scalar reward coefficients, NOT a measured 77.9%
share of the parameter gradient. [Timeline](validation/failure-timeline.json)

### Mechanism supported by the implementation and probes

The exact implemented reverse surrogate is `-reward * log P(sampled path)`,
with one raw sequence coefficient applied to every token. Four different
prompts supply one draw each. There is no prompt baseline, reward clipping,
reference-model retention loss or auxiliary CE in this primary configuration.
A negative reward lowers the sampled path's probability, including its chosen
closing tags. Negative rewards alone are not an implementation sign error:
this is a valid REINFORCE direction for the chosen surrogate. With tiny batches,
large between-prompt/style/length offsets create a high-variance update with
no direct anchor preserving already-good response structure.

At the original weights, the first sampled high response had P(end thinking)
0.5298. Its detached reward -50.58 gives a positive direct loss derivative
5.945 on that selected closing-tag logit after dividing by four. Gradient descent
therefore pushes this logit DOWN. The same response's EOS derivative was only
0.0000497, because EOS probability was already near one. This is an isolated
logit-gradient term, not proof that one term determines the shared-parameter
AdamW update. It identifies concrete harmful pressure consistent with the
later fixed-prefix exit regression.

Truncated responses were excluded entirely. As completion deteriorated, those
bad trajectories supplied no training gradient, while the remaining completed
answers kept receiving mostly negative sequence rewards. The last 11 updates
used only 16 accepted answers out of 44 attempted prompts. This censoring and
accepted-only batch normalization change the estimator and leave the actual
looping behavior without explicit correction. Increasing the cap prolonged
observed loops rather than restoring completion.

There is a separate approximation caveat after removing beams: Qwen's canonical
path probability and the student's sampled path probability are not generally
normalized distributions over the same text events. For example, two student
paths decoding to one text can receive an extra path-entropy incentive that a
true text-level KL would not have. The implementation labels this as mode A,
not exact cross-tokenizer KL. Its contribution to this failure is unisolated.

### Limitations and next experiment

The code audit and existing sign/causal/EOS tests did not expose a reversed loss
sign or an off-by-one EOS mask. They cannot establish that every numerical or
implementation issue is absent. These probes explain plausible mechanisms
and locate the learned behavioral regression; they do not separate the causal
contributions of LR, teacher conditioning, reward variance, censoring and path
approximation. Neither clipping nor finite values established healthy learning.

Finish the unchanged execution evaluation before making a quality claim. A
controlled next test should reduce variance using multiple same-prompt draws
and an independent/leave-one-out baseline, and separately test retention via
original-student KL or supervised CE. Unfinished rollouts need an explicitly
documented treatment rather than progressively extending the cap. Keep the LR
fixed when testing these changes; do not silently modify the finished baseline.
