# D2: all-example off-policy GOLD distillation

The two-update A10 pilot and the separate 2M-token training screen completed.
The screen reached **2,000,096 input tokens / 61 updates**, with finite losses
and gradients and peak allocated memory **15.423 GiB**. Greedy and SQL pass@4
[evaluation is running](https://modal.com/apps/ansh251/main/ap-wl3QXRkK2ptjoUGkGOhGO3);
D2 quality results are pending. The latest repository suite passed 318 tests,
with one CUDA-only skip. See [measured status and limitations](Takeaways.md).
The selected checkpoint and data identity are recorded in
[initializer provenance](validation/student-initializer.json).

## Frozen behavior

- Student: native approximately 50M Transformer, initialized from the completed
  `qwen-filtered-high-token-share-8m-20261215-v1` weights (8,000,025
  training tokens, 244 updates). This is the selected four-budget SFT run,
  not the earlier sequential-forgetting mitigation checkpoint.
- Teacher: frozen `Qwen/Qwen2.5-Coder-7B-Instruct`; `prepare` resolves its revision
  to an immutable SHA and caches model weights on CPU before GPU allocation.
- Data: existing fixed TRAIN responses, retaining only the 7,454 accepted
  high examples from the initializer's complete audit; 85% high / 15% old input tokens using
  the shared deterministic sampler. Old SQL/abstention probabilities are 95:5
  by example, retaining zero/low variants. No generated training rollouts.
- **All sources use the same GOLD loss. Hard CE weight is zero**, including old
  SQL and abstention. Teacher/student temperatures are 1; no top-k/top-p filter.
- Student context 4,096; teacher limit 8,192. Whole-example context violations,
  text/byte mismatches and malformed masks fail explicitly rather than truncate.
- Muon peak 0.001, companion AdamW 0.0001, hidden decay zero, embedding decay
  0.01 and norm decay zero. These are conservative pilot defaults, not tuned
  quality winners. Clip at 1; batch target 32,768 student input tokens.
- Schedule: 3% warmup then cosine over 8M **additional** input tokens. A 2M
  screen retains this schedule; continuation does not restart warmup.

## How one example reaches the loss

1. Recover the exact published prompt and assistant body at the stored mask
   boundary. Preserve original student IDs and assistant-only targets.
2. Render Qwen's native chat prompt with the same user input and a fixed
   teacher-only format instruction. Do not put the reference answer in that
   prompt. Encode the identical assistant body separately, then append teacher
   EOS. The student never receives Qwen's system instruction or token IDs.
3. Convert both ByteLevel BPE sequences to completion-relative UTF-8 spans,
   verifying exact byte reconstruction. Align the full completion and the EOS
   event. Split Unicode bytes are retained, not merged using ambiguous character
   offsets. This implementation deliberately rejects unsupported non-ByteLevel
   content rather than claiming generic tokenizer support.
4. For target at position t, project normalized hidden features at t-1. This
   includes the first assistant token and the predictor for EOS, while excluding
   all prompt/padding targets.
5. Use pinned upstream GOLD's Bayesian merging, matched teacher-to-student
   subprobability loss (`beta=0`) and sorted unmatched L1, with weights 1/1.
   The final hybrid objective is not exact full-vocabulary forward KL.
6. Backpropagate through student features/readout only. Teacher encoder and head
   are frozen. Project eight aligned groups at a time, with checkpoint
   recomputation to avoid retaining full sequence-by-vocabulary student logits.

The numerical kernels are vendored from Hugging Face TRL commit
`4067773a13224979052877f25efe6a93ce3a5568` with its Apache license in
`LICENSE-GOLD`. The local adapter supplies strict coverage checks, causal
shifting, chunking, FP32 loss probabilities, and an explicit one-to-one EOS
alias: student EOS and Qwen's end-of-assistant token spellings differ.
EOS is included on both sides; no hard-label EOS CE is added.

Upstream matched loss uses subprobability masses and can be negative. It is
logged as `matched_loss`, not as a guaranteed nonnegative exact KL. Do not clamp
it to zero or change normalization merely to make a chart look conventional.

Each row is reduced by its number of aligned groups; row contributions are
weighted by valid student assistant targets over the whole accumulation window.
Chunk size and microbatch boundaries therefore do not reweight short examples.
Input-token mixture shares are distinct from loss weights/assistant-token shares.

## Code map

| File | Purpose |
|---|---|
| `config.py` | Recipe, fixed schedule, initializer and baseline identities |
| `data.py` | Exact student masks and teacher-native paired tokenization |
| `filtering.py` | Preserve the initializer's accepted high TRAIN IDs and audit hashes |
| `metrics.py` | Only the five requested evaluation metric groups |
| `alignment.py` | Strict byte alignment and pinned kernel configuration |
| `gold_reference.py` | Upstream numerical loss kernels with source attribution |
| `loss.py` | Causal, chunked all-example distillation |
| `checkpoint.py` | Atomic native checkpoints and exact optimizer/sampler/RNG resume |
| `train.py` | CPU preparation, frozen diagnostics and sequential A10 training |
| `evaluate.py` | Measured tables, CSV and per-checkpoint takeaway |
| `pass4.py` | Preserve four candidates per SQL prompt and aggregate execution pass@4 |
| `run.py` | Explicit modes, durable coordinator and cached-generation resume |

The shared native model exposes `forward_hidden`, used by ordinary forward
and D2; its output/readout and previous training behavior are unchanged.
Optimizer construction, published data iteration, token-share sampling, native
export, vLLM generation and MySQL judgment reuse existing project utilities.

## Commands (run only when authorized)

Run from the repository root in the environment containing the project's locked
dependencies. Remote training uses the shared Python 3.13.15/Torch environment;
vLLM evaluation uses the existing pinned 0.11.0 evaluation image. No TRL Trainer
dependency is installed: only the pinned, licensed kernels are retained.

```sh
# CPU preparation and pinned teacher cache; no GPU.
modal run --profile ansh251 --env main \
  -m SFT.distillation.off_policy_kd.run::run --label d2-gold-01 --mode prepare

# Two-update correctness/memory pilot: independent label d2-gold-01-pilot.
modal run --profile ansh251 --env main \
  -m SFT.distillation.off_policy_kd.run::run --label d2-gold-01 --mode pilot

# Separate 2M screen with automatic initializer/D2 evaluation, including pass@4.
modal run --detach --profile ansh251 --env main \
  -m SFT.distillation.off_policy_kd.run::run --label d2-gold-01 --mode screen --target 2000000

# Explicit evaluation from its immutable 2M snapshot.
modal run --profile ansh251 --env main \
  -m SFT.distillation.off_policy_kd.run::run --label d2-gold-01 --mode evaluate --target 2000000
```

Review the measured 2M result before continuing to 4M or 8M with the same label,
settings and `--mode train`. `--peak-lr` must remain identical on resume. A new
recipe requires a new label. Re-running pilot mode adds at most two updates to
its independent pilot checkpoint; it never starts the main screen.

For a greedy-only recovery, use `--mode evaluate-greedy` with the existing
label and token target. This keeps the same frozen panel, 1,536-token cap,
parity checks and MySQL scorer, reuses saved greedy shards, and does not generate
or score sampled pass@4 candidates. Reports use an additional `-greedy` suffix
so earlier full reports remain intact; omitted pass@4 is unmeasured, not zero.

GPU allocation is A10, one container at a time. The completed pilot measured
approximately 549–558 input tokens/second; this two-update measurement includes
the training workload and is not an end-to-end evaluation-time estimate.
No hosted W&B or credential secret is required for D2 training. D2
evaluation exports the selected metrics as JSON/CSV with no W&B charts.

## Analytical metrics and artifacts

| Evaluation metric group | Interpretation |
|---|---|
| Zero/low/high SQL execution accuracy | Actual query quality |
| Format and length adherence, separately by budget | Requested response behavior |
| Reasoning token median/p90 | Drift toward excessive thinking |
| Abstention correctness proxy and false abstention | Refusal preservation versus over-refusal |
| Correct-to-wrong and wrong-to-correct counts versus initializer | Forgetting hidden by net accuracy |

The user additionally requested **SQL execution pass@4**, exported separately
from greedy accuracy for zero/low/high. Four stochastic candidates per prompt
use temperature 0.8, top-p 0.95, no top-k restriction, seed 42 and a 1,536-token
total response cap. A prompt passes if any completed candidate executes to the
correct result. Empty, unrunnable or truncated candidates fail; format and
length remain separate greedy measurements. The initializer receives the same
sampled evaluation. With exactly four candidates, pass@4 is the mean observed
any-success fraction. Raw candidate IDs and finish reasons are retained.

Strict scores, KD loss,
matched mass and coverage are excluded from evaluation tables/CSVs. The shared
judge's raw compatibility artifacts may contain additional internal flags;
D2 disables its W&B metric publication and projects only the above groups.
Training loss/coverage/resource records are implementation diagnostics only.

`probe.json` freezes four TRAIN examples per kind/budget by hashed example ID.
Compare `diagnostics-initial.json` with later `diagnostics-<tokens>.json` on those
same examples; a changing training batch is not a fixed loss probe. All-zero
coverage is never reported as a valid zero loss: alignment failures stop the run.

Volume `ansh251/main/sqlgen-sft-data`, mounted paths:

```text
/vol/sft/distillation/off_policy_kd/<label>/manifest.json
/vol/sft/runs/d2-<label>/history.jsonl
/vol/sft/runs/d2-<label>/diagnostics-*.json
/vol/sft/runs/d2-<label>/snapshots/tokens-2000000.pt
/vol/sft/distillation/off_policy_kd/<label>/results/<evaluation>/Takeaways.md
```

Training JSONL also records source-token counters, LR, gradient clipping and
resource metadata for reproducibility; those are not substitutes for quality
measurements. Validation uses the same 2,328-prompt vLLM/MySQL panel and first evaluates the selected filtered-high token-share initializer on that
exact panel before pairing changes. Its prior evaluation used a different panel
and is not silently reused for forgetting counts.
Evaluation is greedy, 1,536 total output tokens, and the student EOS; reasoning
ceilings are checked independently. Raw invalid/truncated predictions remain
in the denominator. A correctly trained frozen teacher is not assumed to be
strong on abstention: inspect the per-kind initial diagnostics before the screen.

## Durable execution and evaluation recovery

`screen_d2` runs preparation, training, initializer evaluation and D2 evaluation
under a remote coordinator. `evaluate_d2` resumes only evaluation: it does not
reload the 7B teacher or repeat training. Checkpoints preserve optimizer,
sampler and RNG state; preparation verifies initializer and accepted-ID hashes.

Generation checks the exported model against a native BF16 reference, writes
greedy shards of 256 prompts and sampled shards of 64 SQL prompts, and commits
each shard to the Modal volume. Completed generation is detected before GPU
allocation. The CPU judge commits execution chunks of 96 candidates, so scoring
can resume independently of inference. The same populated MySQL fixtures and
read-only execution rules apply to initializer and D2 outputs.

Each judgment invocation starts MySQL with a fresh temporary data directory and
socket, terminating the server before cleanup, including exception paths. This
avoids collisions when Modal reuses a warm worker for greedy and pass@4 scoring.
Malformed candidate SQL that hits SQLGlot's recursion limit or its observed
internal attribute error counts as a failed candidate. Fixture or database
infrastructure failures still surface; they are not counted as model mistakes.

For this run, resume evaluation without retraining using:

```sh
modal run --detach --profile ansh251 --env main \
  -m SFT.distillation.off_policy_kd.run::run \
  --label d2-filtered-high-20261216-v1 --mode evaluate --target 2000000
```

## Validation and limitations

CPU tests cover byte/Unicode alignment, context/mask rejection, causal first
token and EOS, exact chunk/reference loss agreement, chunk-independent student
gradients, no teacher gradients, zero loss for identical distributions,
shared-model hidden equivalence, LR boundaries and exact checkpoint resume.

The [actual-tokenizer check](validation/tokenizer-compatibility.json) passed
three representative CPU pairings with full completion coverage and 24,996
mapped vocabulary entries including EOS. These counts are not probability
mass and do not establish whole-dataset alignment coverage.

No SQL-quality result is claimed until the initializer and D2 evaluations finish. Approximate
cross-tokenizer matching and inherited teacher errors remain limitations; old
replay now relies on teacher probabilities rather than gold-label CE.
The next step is the paired 2M quality comparison before any training extension.
