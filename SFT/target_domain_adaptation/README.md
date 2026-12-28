# SFT-2: target-domain adaptation

Adapt the unchanged original50M SFT model to the finalized RL domain before
considering GRPO. This experiment performs supervised completion-only CE,
not distillation or RL. Nothing automatically launches GRPO.

## Frozen inputs and split

The original checkpoint is
`/vol/sft/runs/qwen-filtered-high-token-share-8m-20261215-v1/latest.pt`, SHA256
`bc484093a142eb2ec6fcefff2766afcfbb746f593a1383cfc8730e64a508d4ff`.
It is verified before preparation/training; its optimizer is not inherited.

Read the existing capability snapshot for the frozen dataset
`/vol/rl_data/rl-mysql-20261226-v1/final-20261227-v1/` rather than validate
all references again. Of2,265 eligible training examples, one normalized
question duplicates validation and is quarantined only in the experiment
manifests. The source dataset remains unchanged.

- Adaptation: **1,358**, grouped by database/schema and duplicate questions.
- GRPO-exclusive: **906**, unavailable to the SFT-2 training loop.
- Independent validation: **219**, unchanged.
- Original replay: **155** existing Qwen targets from the cached200-label
  audit:124 accepted and31 needs-review without any concrete incorrect aspect.
  Any cached incorrect aspect excludes the source task. Four reasoning budgets
  remain represented:37 zero,42 low,39 medium and37 high.

`planning.py` constructs connected components for database IDs, normalized
schema text and normalized questions. A subset-sum heuristic prioritizes the
60:40 count target, then balances source, difficulty and observed SQL operations.
The assigned IDs, labels, tokenized records, epoch order and checksums are
persisted before any optimizer update. Context is never silently truncated.

Existing RL prompt IDs are reused after proving equality with the original
SFT serializer. The saved reference query becomes the zero-thinking assistant
target `<budget>zero</budget>\n<sql>\n...\n</sql>` followed by actual EOS0.
Replay keeps its original reasoning, SQL and token IDs. No new reasoning or
teacher answers are generated. User/role-header/PAD labels are all `-100`.

## Training and smoke gates

Two A10s use the existing DDP wrapper and
`distributed_training.ddp_core.accumulated_backward`. Whole examples are
partitioned between ranks; the shared core accounts for unequal completion
lengths before DDP averages gradients. Unrelated examples are not concatenated.

The mixture is80:20 **by example presentations**, not by input tokens or loss.
Each epoch makes one pass over adaptation and samples replay with replacement.
The exact observed source input-token shares are logged separately.

Use fresh AdamW(default betas0.9/0.999, eps1e-8, weight decay0.01), peak LR2e-5,
3% linear warmup then cosine over the frozen three-epoch/321-update plan,
global batch16, per-rank microbatch2 with accumulation, gradient clipping1.
BF16 autocast retains FP32 master parameters and optimizer state.
Between adaptation epochs, restore the SFT-2 optimizer and global LR count.

Run an isolated two-update single-GPU smoke, the existing CUDA/NCCL mathematical
preflight, then an isolated two-update DDP smoke. Verify finite losses/gradients,
distinct rank data, exact final parameter equality between ranks, model/EOS
masking, and checkpoint save/reload. Smoke weights never initialize adaptation.
Smoke success does not imply improved query correctness.

No W&B subscription is required. Each epoch writes JSONL loss/LR/gradient,
input and supervised-token counts, example/token mixture counts, throughput,
memory and timing, plus an atomic native checkpoint and integrity metadata.
Nonfinite values, failed checkpoint integrity or worker failures stop training.

## Evaluation and profiling

After each epoch, evaluate all219 target validation prompts greedily and with
eight independent T=1/top_p=1/top_k=-1 samples. Report sampled pass@1/4/8,
syntax parseability, native missing-table/column errors, format, reasoning-budget
adherence, response/reasoning lengths and truncation. Malformed SQL has unknown
schema grounding, rather than receiving a clean grounding score.

The original-domain panel uses32 archived questions under all four budgets.
Zero/low/high reuse their exact archived prompts. The older panel omitted
medium, so the production `change_budget` formatter changes only its budget
instruction; schema/question/reference/fixture content is preserved. Baseline
and every epoch use this same fixed128-prompt panel and the historical judge.
This smaller panel must not be compared directly with old full-panel accuracy.

Reuse the1,752 saved baseline validation samples only after checking original
checkpoint SHA, source dataset SHA, exact prompt IDs and sampling settings.
Recompute exact SQL parseability from their saved responses. Baseline greedy
validation and the fixed four-budget panel are measured on this new cohort.

Native weights are exported using the existing RoPE/readout mapping. Each
vLLM replica must match native FP32 or BF16 four-token greedy references.
Use vLLM0.11.0,64 active sequences/GPU,65,536 KV slots, prefix caching,
chunked prefill and two independent replicas. A10 memory is not enlarged
speculatively. The1536-token response cap remains subject to4096 context.

Select the best completed epoch by target greedy accuracy, then sampled
pass@1, then original-domain accuracy, with an earlier epoch breaking ties.
All four historical budget scores remain visible even if target performance
improves. Profile64 fixed GRPO-exclusive prompts(35 easy,19 medium,10 hard)
with eight samples each for both original and best SFT-2 checkpoints. Mixed
group thresholds5/20/50% are experimental heuristics, not guarantees.

## Execution, deadline and recovery

All artifacts go to the `rl-exp` workspace, `sqlgen-sft-data` volume:
`/vol/sft/target_domain_adaptation/sft2-20261228-v2/`.
The earlier `v1` contains preparation only; it has no adaptation updates.

The resumed attempt starts2026-12-28 at09:31:05 UTC(15:01:05 IST), with a
fixed deadline11:01:05 UTC(16:31:05 IST), including evaluation/profiling.
Use a detached CPU coordinator so a disconnected laptop does not own the
sequence of training/evaluation calls:

```sh
modal run --detach --profile rl-exp \
  -m SFT.target_domain_adaptation.run::main --deadline 1798455665
```

The coordinator and worker checks use the same fixed deadline. It cancels
active invocations on timeout/error and persists completed artifacts. GPU
functions have short idle windows and exit between training/inference stages.
Finished epochs and inference batches resume; there is no LR sweep or dataset
search. The coordinator will not start an additional epoch when time is too
short. A failed incomplete epoch is rerun from the preceding complete snapshot;
completed epochs, output batches and checkpoints are preserved.

Local tooling is the repository virtual environment. Training/CPU preparation
reuse the locked Python3.13/Torch2.10 project image; vLLM retains its separate
Python3.12 environment. Reporting has a separate CPU-only matplotlib image.
No project dependency versions, credentials or W&B settings are changed.

## Checks and results

Twelve focused tests cover database/question isolation, validation exclusion,
80:20 example accounting, serialization-stable resume plans, LR boundaries,
completion/EOS masks, pass@k, missing-outcome bounds and paired forgetting.
All six existing DDP tests also pass. Modules compile. Actual single-GPU and DDP smoke checkpoints pass;
the existing CUDA/NCCL preflight reports relative gradient errors below4e-8.
The experiment records actual ranks/versions/measurements in persistent files.

`Takeaways.md` is generated from completed measurements, including partial
run status and limitations. `summary.json`, `state.json`, `epoch-N/history.jsonl`,
`evaluation-N/{eval,profile}/rollouts.jsonl`, raw inference batches, metric JSON,
parity files and loss/LR plots provide offline logs. Exact provider-billed cost
is reported only if available; measured GPU seconds are kept separately.

`paired-and-missing-outcome-analysis.json` compares the same scored prompt
cohort and reports correct→wrong/wrong→correct transitions. If the verifier
marks a candidate unavailable, its reward remains unknown; full-population
pass@k bounds and available-group counts expose the missing outcome.
