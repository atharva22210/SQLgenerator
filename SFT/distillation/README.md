# Distillation: off-policy, on-policy, and self-distillation

Status: D2 GPU pilot passed December 16, 2026; the separate 2M-token screen
is running. Evaluation will include SQL pass@4. Quality results are pending. See [D2 implementation and commands](off_policy_kd/README.md).
D1 is excluded from the new run matrix; existing SFT experiments remain
historical references. Other distillation arms remain plans.

## Question and predictions

Can distillation improve our approximately 50M SQL model while preserving its
zero/low thinking and abstention behavior? Does scoring student-generated
prefixes help more than scoring fixed dataset prefixes? Does reward
extrapolation improve on ordinary context self-distillation?

Predictions, not measured results:

- On-policy feedback may address mistakes the student actually encounters.
- Verified self-training may improve execution accuracy but overrepresent easy
  questions with high candidate acceptance.
- Old-task replay should help preserve zero/low behavior.
- G-OPD/ExOPD may improve or destabilize learning; superiority is not assumed.

## Common starting point and controls

Start every arm independently from the same completed replay-trained checkpoint:

```text
Workspace: ansh251
Environment: main
Volume: sqlgen-sft-data
Mounted initializer:
/vol/sft/runs/qwen-filtered-high-token-share-8m-20261215-v1/latest.pt
```

D2 now starts from the user-selected December 15 token-share SFT run, trained
on zero/low/medium/high SQL and abstention with filtered high data. It completed
8,000,025 input tokens in 244 updates. Its SFT token shares were 23.75% zero SQL,
27.95% low SQL, 27.68% medium SQL, 15.62% high SQL, and 5% abstention. D2
retains its 7,454 accepted high examples but keeps the separately agreed 85/15
distillation mixture. This supersedes the earlier replay/pretraining initializer.

This model already supports the response formats. Stage 1's
high-format adherence was zero, which could starve a strict self-training
acceptance filter. Do not initialize an arm from another distillation arm.

Keep the custom BPE tokenizer, model architecture, 4,096-token context, schema
and question inputs, response format, and evaluation panel fixed. Preserve
checkpoint/tokenizer/data hashes in every run manifest.

All new arms use **85% high-task / 15% old-task replay by non-padding student
input tokens**. Within old-task replay, preserve the existing sampler:

- SQL versus abstention: **95:5 example-sampling probability**, not token share.
- Zero and low variants remain represented as in the previous old-task stream.
- **D2 uses GOLD distillation on every sampled example**, including old-task
  SQL and abstention. Hard-target cross-entropy weight is zero everywhere.
- This supersedes D2's earlier proposal of supervised loss on old replay.
  Other arms' replay losses must be finalized before implementing those arms.

The selected initializer used 5% abstention tokens, not pretraining replay.
D2 adds no separate pretraining stream. The historical naive high-only and replay runs
are references, not equal-compute controls for additional training. Without a
new matched SFT continuation, an improvement over the initializer cannot be
attributed exclusively to distillation rather than further training.

Retain the published SQL reasoning ceilings: zero = no thinking block,
low = at most 55 tokens, medium = at most 79, high = at most 512. Existing
low-abstention examples retain their own 400-token ceiling. Measure all ceilings
with the student tokenizer. Keep the existing `<budget>...</budget>`, optional
`<think>...</think>`, and SQL/refusal formatting unchanged in this comparison.

## Five new arms

| ID | Method | High-task training signal | Main comparison |
|---|---|---|---|
| D2 | Off-policy cross-tokenizer KD | Frozen Qwen probabilities on fixed dataset-response prefixes, with GOLD alignment | Fixed-prefix baseline for D3 |
| D3 | On-policy cross-tokenizer KD | Student generates responses; frozen Qwen scores their prefixes, with the same GOLD loss configuration | D2 versus D3 |
| S1 | Verified self-training | Student responses that pass execution, format, and budget checks | Improvement and coverage versus initializer |
| S2 | On-policy context self-distillation | Frozen copy of initializer receives privileged training-only reference SQL | Ordinary OPD control for S3 |
| S3 | G-OPD/ExOPD context self-distillation | Same teacher/reference/setup as S2, with reward extrapolation | S2 versus S3 |

D2 and D3 use the same aligned divergence configuration and temperature. Do not
change forward versus reverse divergence at the same time as changing prefix
source: that would obscure why results differ. GOLD's aligned loss is not exact
KL between the two original token vocabularies.

## Qwen probabilities and the custom tokenizer

Use frozen **Qwen/Qwen2.5-Coder-7B-Instruct** open weights on Modal. An external
model-review API key is unnecessary. A forward pass gives logits, and
`log_softmax` gives next-token log probabilities. Teacher parameters receive no
gradients; the student remains trainable.

Use vLLM for response generation. Use chunked Transformers teacher scoring for
the aligned loss rather than serializing full-vocabulary distributions for
every token. vLLM 0.11.0 also supports `prompt_logprobs` and documents `-1` for
full-vocabulary prompt probabilities, but such output is expensive to export.
Scoring must include student-generated prefixes, not merely probabilities of
responses the teacher would independently generate.

Each model tokenizes the same response text with its own tokenizer. Never pass
student token IDs to Qwen or compare probability vectors by raw ID or position.
For example, the student might split `customer_id` into two pieces while Qwen
uses one. Retokenizing text alone does not align the prediction distributions.

Use GOLD's sequence-span alignment, shared-token vocabulary mapping, and
unmatched-vocabulary treatment. Implement the published method rather than
an ad hoc token-count truncation or arbitrary padding operation. Validate SQL
identifiers, punctuation, whitespace, Unicode, formatting tags, response offsets,
EOS, and truncation boundaries. Log alignment coverage and decoding consistency.

GOLD and G-OPD are separate: GOLD addresses tokenizer mismatch; G-OPD changes
the training objective. Do not assume G-OPD itself makes Qwen and our custom
tokenizer directly compatible.

## S1: verified self-training

1. Generate four sampled candidates per high-task **training** prompt.
2. Execute extracted SELECT queries in isolated MySQL training fixtures.
3. Require result agreement, correct format, and thinking-budget adherence.
4. Keep at most one accepted candidate per prompt initially, using a fixed
   seeded selection rule rather than preferring longer traces.
5. Train on accepted responses plus the common old-task replay stream.

Log attempted candidates, accepted candidates, distinct accepted prompts, and
coverage by difficulty/domain. Report generation costs for rejected candidates
too. If acceptance is inadequate, stop and report it rather than silently
relaxing the filter, leaking answers into student prompts, or filling the pool
with validation examples.

This is STaR-style verified self-training. It omits full STaR's answer-conditioned
retry/rationalization step. Execution agreement on a fixture is not universal
semantic equivalence and does not establish that every reasoning sentence is
correct. Abstention remains supervised replay; SQL execution is not an
abstention verifier.

## S2 and S3: context self-distillation and G-OPD

Freeze a copy of the common initializer as teacher. Its training prompt includes
the normal question/schema/budget plus the reference SQL as privileged context.
The student sees only its ordinary inference-time prompt. The frozen reference
policy is the initial student under the ordinary prompt. Teacher-only context
must never enter the student's input, validation generations, or deployment.

Both models use our BPE tokenizer, enabling direct token-probability comparison.
The extra teacher context matters: identical frozen/trainable copies under
identical prompts would initially provide no distillation discrepancy.

S2 uses ordinary on-policy distillation. S3 changes reward extrapolation, with
1.25 as the initial proposed extrapolation factor versus the ordinary setting
in S2. Follow the paper's teacher/reference reward construction and policy
gradient objective; multiplying the entire training loss by 1.25 is not this
ablation. Freeze teacher and reference for the first experiment. Log their
identities, prompt differences, reward statistics, policy ratios, and clipping.
Do not claim the privileged-context teacher is stronger until measured on a
training-only diagnostic sample.

## Resource plan and milestones

Run one experiment at a time. Avoid separate idle inference/scoring GPUs.
On one GPU, explicitly schedule generation, scoring, and updates, unloading or
offloading engines where needed. Verify memory fit rather than assuming a
7B teacher plus vLLM caches and training state will fit on an A10.

1. Run bounded correctness and memory checks: student export parity,
   assistant/EOS masks, alignment, teacher/reference freezing, gradient flow,
   checkpoint resume, and actual metric files. Check S1 acceptance and the
   context teacher's usefulness on training-only samples.
2. Screen **S1, S2, S3, D2, D3**, sequentially, at **2M additional student input
   tokens per arm**. Reuse the established 32,768-token batch target where it
   fits; choose and record a stable distillation LR in the bounded pilot rather
   than assuming the SFT LR automatically transfers.
3. Promote promising arms to **8M additional input tokens**, saving exact
   2M/4M/8M checkpoints and sampler/RNG state. Compare equal-budget checkpoints;
   do not compare a 2M screening result as if it received 8M.
4. Refresh on-policy rollouts throughout training. Record generating checkpoint,
   sampling distribution, rollout age and update reuse. Keep policy-gradient
   sampling probabilities and any importance corrections consistent with the
   implemented objective. A single frozen rollout cache becomes off-policy as
   the student changes.

Record actual input and supervised tokens separately. For S1, count accepted
training examples toward the update budget and attempted/rejected candidates
toward generation cost. Do not silently change loss normalization, replay
sampling, or token-budget definitions between arms.

The screenshot's $5–$7 estimate is not an approved cost forecast. Measure pilot
generation, teacher scoring, updates, evaluation, and peak GPU memory; estimate
wall time and dollars from that evidence before the full queue. New experiments
require an explicit execution instruction after implementation is reviewable.

## Evaluation and interpretation

Use the same 576 held-out SQL questions under zero/low/high and 300 abstention
anchors under zero/low: **2,328 prompts per checkpoint**, generated with the
existing greedy vLLM evaluation settings. Preserve malformed/truncated outputs
as failures. Never use this panel to generate or filter training targets.

Report separate columns, not only a combined score:

- Zero/low/high MySQL execution accuracy.
- Format adherence, including the requested budget marker.
- Thinking-length adherence and reasoning-token distributions.
- Abstention proxy accuracy and false abstention on answerable SQL prompts.
- Paired correct-to-wrong and wrong-to-correct counts versus the initializer.
- Coverage/acceptance, alignment failures, teacher calls, throughput, GPU memory,
  and generation/scoring/training/evaluation costs separately.

D2 evaluation is limited to the five requested groups above: SQL accuracy,
format/length adherence, reasoning-length quantiles, abstention/false abstention,
and paired correctness transitions. Loss/alignment measurements remain internal
training diagnostics, not additional evaluation criteria.
Exclude the previously discarded F1/F2/F3 metrics.

The first screen uses one seed; small gaps are provisional. Any final superiority
claim needs repeated seeds or an explicit single-seed limitation, and an untouched
test set would be needed for a clean final generalization estimate.

## Planned artifacts

Keep implementation and per-arm analysis together under this folder:

```text
SFT/distillation/
  README.md
  off_policy_kd/
  on_policy_kd/
  verified_self_training/
  context_self_distillation/
  generalized_on_policy_distillation/
  results/<label>/
```

Each experiment's `Takeaways.md` should contain question, prediction, controlled
settings, measured results, explanation, limitations, and next experiment.
Save run manifests, resumable checkpoints, JSONL training history, evaluation
JSON, acceptance/alignment diagnostics and source links. Persist offline metrics
and produce local CSVs/plots without requiring the expired hosted W&B trial.
Do not label configured logging as verified until actual history is inspected.

D2 now has its own [implementation details and commands](off_policy_kd/README.md)
and [measured takeaways](off_policy_kd/Takeaways.md). Its A10 pilot and 2M-token
training screen completed; paired greedy and pass@4 evaluation is running.
Other arm subfolders remain planned. D2 quality improvement is not yet measured.

## Sources

- [GKD: On-Policy Distillation of Language Models](https://proceedings.iclr.cc/paper_files/paper/2024/file/5be69a584901a26c521c2b51e40a4c20-Paper-Conference.pdf).
- [GOLD: authors' cross-tokenizer method explanation](https://huggingface.co/spaces/HuggingFaceH4/on-policy-distillation/blob/f07c96044c74af182c57500250bdfedf2e23b0ff/app/src/content/article.mdx).
- [G-OPD/ExOPD paper](https://arxiv.org/abs/2602.12125) and [official code](https://github.com/RUCBM/G-OPD).
- [STaR: Bootstrapping Reasoning With Reasoning](https://papers.neurips.cc/paper_files/paper/2022/hash/639a9a172c044fbb64175b5fad42e9a5-Abstract-Conference.html).
- [vLLM 0.11.0 probability-output parameters](https://docs.vllm.ai/en/v0.11.0/api/vllm/sampling_params.html).
