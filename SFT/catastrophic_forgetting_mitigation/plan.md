# Frozen mitigation protocol

## Question, prediction and baseline

Can high-thinking behavior be learned without losing no/low SQL and abstention?
The existing naive full-FT run has zero no/low length adherence after 8M new
tokens. Predict that replay best preserves the old behavior; adapter and weight
blends may trade acquisition for retention. These are predictions, not results.

All training starts from the same completed Stage 1 weights. Do not train each
arm from the previous mitigation arm. No/low/high SQL ceilings remain 0/55/512;
abstention keeps its original zero/low instructions and 400-token low ceiling.

## Approved training matrix

| Arm | Setting |
|---|---|
| replay_15 | 85% high SQL, 15% old-task replay by input tokens |
| replay_15_pretrain_5 | 80% high SQL, 15% old-task replay, 5% pretraining by input tokens |
| lora_attention_r16 | Q/V only, rank 16, alpha 32, LR 3e-4 |
| lora_all_r16_lr5e-5 | All seven projections, rank 16, alpha 32, LR 5e-5 |
| lora_all_r16_lr3e-4 | Same, LR 3e-4 |
| lora_all_r16_lr1e-3 | Same, LR 1e-3 |
| lora_all_r64 | All projections, rank 64, alpha 32, LR 3e-4, scale alpha/r |
| rslora_all_r64 | Matched rank/alpha/LR, scale alpha/sqrt(r) |
| lora_plus_all_r16 | All projections, rank 16, alpha 32, LR A=1e-4/B=8e-4 |

Each arm uses 8M non-padding input tokens, batch target 32,768, seed 42, 3%
warmup then cosine, bf16, grad clip 1 and no adapter dropout. Whole examples
can overshoot a token stop by less than one context. LoRA freezes embeddings,
norms and all backbone weights; B=0 initially preserves the exact old function.
Its AdamW uses betas (.9,.95), decay 0. Replay retains the baseline Muon peak
0.003*sqrt(2), zero hidden decay and existing AdamW companion/groups.

Inside the old-task stream, replay the Stage 1 example sampler: 95% SQL/5%
abstention, equally split between zero and low. Outer token shares are balanced
using cumulative token deficits. Input and supervised tokens per source are
logged separately: 5% pretraining input is not necessarily 5% of supervised loss.
The bounded raw pool uses original TRAIN files only, original IDs, no inserted
EOS/chat text, and a masked first token with ordinary next-token labels.

## No-training weight candidates

Blend Stage 1 and naive Stage 2 using Stage 2 weights .3/.5/.7. Also evaluate
.2 original pretrained + .8 naive Stage 2. Finally average the dense merged
weights from the two best compatible all-linear rank-16 LR candidates.
Their adapters are merged before averaging; averaging A/B factors separately
is mathematically a different operation. The screenshot's AdamW/Muon soup is
not used because a matched AdamW Stage 2 checkpoint is absent.

## Main evaluation and selection

Reuse the same 576 SQL questions under zero/low/high plus 300 abstention anchors
under zero/low: 2,328 prompts. Use vLLM greedy inference, output cap 1,536,
64 active sequences, 4,096 KV blocks x 16 tokens, native-model parity before
generation, and isolated MySQL result comparison. Score malformed/truncated
outputs as failures rather than dropping them. Keep raw predictions.

The native check records FP32 and explicitly BF16-parameter reference paths.
Serving remains BF16 throughout. A four-token continuation must exactly match
one reference; differences unexplained by either reference still stop the run.
This avoids treating a precision-dependent argmax change as a failed export.

Report SQL execution, length adherence, format adherence, their original joint
success and **strict success** (correct + length + format). Recompute strict
success for both historical baselines. Report abstention detection as a lexical
proxy and track false abstentions on answerable questions. Preserve paired
correct→wrong and wrong→correct counts and thinking-length distributions.

Run all arms to 8M. The best replay and adapter by harmonic mean of high strict
success and mean zero/low strict success receive additional 2M/4M evaluations
from saved snapshots. This is a transparent finalist heuristic; the Pareto
comparison remains primary and small single-seed gaps are inconclusive.

## Mechanism diagnostics: what changed and why?

Freeze 48 questions (16 per original trace bucket) under three instructions,
plus 16 abstention anchors under zero/low. Select by stable hash before examining
mitigation failures. Do not select only dramatic final failures.

1. **Budget-marker sensitivity:** score the three full budget-marker candidates
   under each matched input. Compare the relative preference matrix and JS
   across requested budgets. This localizes instruction insensitivity to a
   response decision; it does not measure all schema/question understanding.
2. **Teacher-forced component NLL:** keep Stage 1's actual responses fixed.
   Separate format, reasoning and SQL using offsets from the exact full-response
   BPE tokenization. Report all cases and the initially correct/adherent subset.
   Larger format changes with smaller SQL changes support response-policy drift.
   SQL NLL under fixed old prefixes measures conditional imitation, not proof
   of erased knowledge; equivalent SQL can use different tokens.
3. **Opening-prefix intervention:** on those 48 zero SQL questions, supply only
   `<budget>zero</budget>\n<sql>\n`, not the answer. Compare execution with free
   generation on the exact same IDs. Do not celebrate mechanically forced
   format adherence as a capability gain. Recovery supports a scaffolding effect.
4. **Layer displacement:** measure relative L2 changes of each block, embedding
   and final norm from Stage 1. Drift is descriptive, not causal localization.
5. **Local gradient interference:** compare high-task gradients against fixed
   TRAIN-only zero/low/abstention batches. Two examples per task are illustrative;
   negative raw-gradient cosine is not the actual Muon/momentum update direction.
   No validation gradient is applied and live training state is never mutated.

Run these on existing Stage 1/naive checkpoints, then each candidate and the
finalist trajectories. All additional work is evaluation, not extra training
arms. Fixed before/after examples accompany numeric reports.

## Evidence and practical limits

Keep per-experiment Takeaways.md organized as question, prediction, controlled
settings, measured results, explanation, limitations and next experiment.
Generate CSV, a standalone acquisition/retention plot and diagnostics. Use
JSON/JSONL and offline W&B only; no hosted trial is required. Run GPU tasks
sequentially and release idle containers quickly. Test zero-initialization,
merge parity, resume, token shares, scoring and LR boundaries before training.

One seed, repeated use of validation for selection, and single-fixture SQL
agreement limit claims. Replay changes high-data exposure; adapter comparisons
also change optimizer and update parameterization. The raw-pretraining sample
is bounded and its long-document slice policy is explicitly recorded. A strong
mechanism explanation requires agreement between probes and interventions,
not an unsupported claim that a large weight norm or negative cosine caused it.
