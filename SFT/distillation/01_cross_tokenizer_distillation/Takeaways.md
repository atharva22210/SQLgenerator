# Why cross-tokenizer distillation failed

[All experiments](../README.md) · [Plots](plots/) · [Results](results/)

<a id="takeaways"></a>

This experiment tested a way to align models that split text into different
tokens. A formatting failure prevented all queries from running correctly.
Its evaluation used 576 questions per budget for zero, low and high. Keep
these measurements separate from the later [3,061-question comparison](../README.md).

## Question

Can the frozen Qwen 7B teacher improve the 50M student without
breaking earlier reasoning budgets or its ability to decline unanswerable
questions? GOLD aligns text spans when the two models divide an answer
into different tokens. The worked example below shows where that failed.

## Prediction

Fixed-prefix soft targets may improve imitation, but execution improvement and
retention are unmeasured. Old replay now depends on teacher competence because
hard-target CE is zero for every example.

## Controlled settings

See [implementation and recipe](#readme) and the
[verified initializer provenance](results/validation/student-initializer.json). Student initializer: `qwen-filtered-high-token-share-8m-20261215-v1`
(8,000,025 training tokens), selected by the user. Frozen Qwen 7B, unchanged
student BPE, fixed responses, 85/15 high/old input tokens and the same 7,454
accepted high TRAIN examples as that checkpoint. Matched-forward plus unmatched
GOLD loss, temperature 1, EOS included, and the existing evaluation panel.

## Measured results

![Greedy SQL result matches before and after GOLD](plots/execution.png)

The 2M-token screen completed **2,000,096 additional input tokens in 61
updates**. Loss and gradient norms remained finite throughout. At the time, the suite ran 318 tests with one CUDA-only skip.
The bounded two-update A10 pilot previously completed at 65,695 input tokens
with finite loss/gradients and no teacher gradients.
See [pilot measurements](results/validation/gpu-pilot.json).

| Training measurement | Observed |
|---|---:|
| First / final batch GOLD loss | 1.14050 / 0.387761 |
| Gradient norm range | 0.2912–1.3008 |
| Updates clipped at norm 1 | 8 / 61 |
| Peak allocated GPU memory | 15.423 GiB |
| High / old input tokens | 1,700,101 / 299,995 |
| Final Muon LR | 0.00087834 |

These are optimization measurements, not SQL quality results. The final LR
remains positive because this is the 2M stop on an 8M-token schedule.

### Greedy evaluation

| SQL budget | Starting accuracy | After GOLD | Starting length adherence | After GOLD |
|---|---:|---:|---:|---:|
| Zero | 337 / 576 | 0 / 576 | 99.31% | 0% |
| Low | 338 / 576 | 0 / 576 | 80.03% | 0% |
| High | 324 / 576 | 0 / 576 | 98.09% | 0% |

After GOLD, format adherence was zero in every group. Both abstention groups scored zero
on the abstention proxy. The full panel had 2,328 prompts. The final evaluation
used greedy decoding. Sampled pass@4 was skipped for the trained checkpoint.
[Starting checkpoint metrics](results/baseline-greedy-results.json) ·
[Final checkpoint metrics](results/full-greedy-results.json) ·
[Final evaluation run](https://modal.com/apps/ansh251/main/ap-EOizyOnArIIZNRFiZlDrkU)

## Explanation

All 256 outputs in the first shard closed the budget tag and repeated `>`.
On three prompts, the original weights gave the needed newline over 99.99%
probability. The GOLD weights gave `>` over 99.7% on those same prompts when
scored directly in PyTorch. [Native checkpoint probe](https://modal.com/apps/ansh251/main/ap-glBJgMZ7EBaBlX0i0VgL89)

Here is a worked example with made-up probabilities. Qwen emits `>\n` as
one token. The 50M model emits `>` and then a newline. Suppose the student
gives those steps 90% and 80%. Multiplication gives a 72% probability for
the whole sequence. If Qwen gives the same sequence 80%, a direct comparison
of those two sequences would compare 80% with 72%.

| What GOLD compares | Qwen side | Student side |
|---|---|---|
| Shared newline entry | A newline before closing the tag | The 72% score for closing the tag and then emitting a newline |
| Shared `>` entry | A single closing `>` | The score for emitting `>>` |
| Unmatched entries | Qwen's 80% for `>\n` | A probability at the same rank among the student's unmatched entries |

GOLD groups the correct byte spans, then scales the last student's token
distribution by the probability of the first `>`. The entries keep their old
token names. The multiplication itself gives the right probability for the
observed token path. Comparing the scaled entries by those names is where
different continuations get paired. See [the merge and loss code](off_policy_kd/gold_reference.py).

On 20 training examples, lowering the loss pushed the correct newline logit
down at that position every time. The direct push toward `>` was substantial
on one example and negligible on the other 19. During fixed-prefix training,
the dataset supplies the next correct prefix even when the student predicts
the wrong token. At generation time, a wrong `>` changes what the model sees
next. [Gradient probe](https://modal.com/apps/ansh251/main/ap-Ik7F8shDKDmxDADGDoHplk)

## Limitations

The probe isolated one loss group at the starting checkpoint. It did not track
all the parameter updates that led to repetition. The run used pure GOLD,
with zero hard-target cross-entropy, and one seed. The results leave open how
much underlying SQL knowledge survived. The tokenizer checks covered three
representative cases and mapped 24,996 shared entries including EOS.
[Tokenizer checks](results/validation/tokenizer-compatibility.json)

## Where this led

The [Qwen comparison](../02_qwen_distillation/Takeaways.md) used a student
and teacher with the same vocabulary. For our 50M student, we then tried
[learning from its own verified answers](../03_off_policy_self_distillation/Takeaways.md).
Both approaches avoid the specific token alignment problem above.

## Supporting records

Expand a record for its exact settings, evidence and follow-up.

<a id="readme"></a>

<details>
<summary>Historical implementation, checks and run commands</summary>

The two-update A10 pilot and 2M-token screen completed. The screen reached
**2,000,096 input tokens in 61 updates**, with peak allocated memory of
**15.423 GiB**. The greedy evaluation found **0% SQL accuracy** across all
three budgets. See [results and failure analysis](#takeaways) and the
[replacement plan](../README.md). The commands below preserve the historical
run configuration.

### Frozen behavior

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

### How one example reaches the loss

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

### Code map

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

### Commands (run only when authorized)

Run from the repository root in the environment containing the project's locked
dependencies. Remote training uses the shared Python 3.13.15/Torch environment;
vLLM evaluation uses the existing pinned 0.11.0 evaluation image. No TRL Trainer
dependency is installed: only the pinned, licensed kernels are retained.

```sh
## CPU preparation and pinned teacher cache; no GPU.
modal run --profile ansh251 --env main \
  -m SFT.distillation.off_policy_kd.run::run --label d2-gold-01 --mode prepare

## Two-update correctness/memory pilot: independent label d2-gold-01-pilot.
modal run --profile ansh251 --env main \
  -m SFT.distillation.off_policy_kd.run::run --label d2-gold-01 --mode pilot

## Separate 2M screen with automatic initializer/D2 evaluation, including pass@4.
modal run --detach --profile ansh251 --env main \
  -m SFT.distillation.off_policy_kd.run::run --label d2-gold-01 --mode screen --target 2000000

## Explicit evaluation from its immutable 2M snapshot.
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

### Analytical metrics and artifacts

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

### Durable execution and evaluation recovery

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

### Validation and limitations

CPU tests cover byte/Unicode alignment, context/mask rejection, causal first
token and EOS, exact chunk/reference loss agreement, chunk-independent student
gradients, no teacher gradients, zero loss for identical distributions,
shared-model hidden equivalence, LR boundaries and exact checkpoint resume.

The [actual-tokenizer check](results/validation/tokenizer-compatibility.json) passed
three representative CPU pairings with full completion coverage and 24,996
mapped vocabulary entries including EOS. These counts are not probability
mass and do not establish whole-dataset alignment coverage.

Approximate
cross-tokenizer matching and inherited teacher errors remain limitations; old
replay now relies on teacher probabilities rather than gold-label CE.
The [completed evaluation](#takeaways) found a failure at the budget tag. We stopped this approach.

</details>
