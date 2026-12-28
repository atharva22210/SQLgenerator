# SFT-3: Easy/Medium Curriculum Adaptation

This experiment starts afresh from the original SFT-1 weights, removes hard
records from the frozen SFT-2 adaptation/GRPO/validation splits, and tests whether
an easy/medium curriculum improves execution correctness and useful GRPO reward
contrast. Previous datasets, checkpoints and experiments remain intact.

The user authorized training and evaluation, up to 6M additional input tokens,
with a 90-minute cloud runtime cap. No GRPO starts automatically.

## Protocol

- Reuse existing encoded adaptation labels, screened replay, populated fixtures,
  cached audits and verifier eligibility. No collection, JEV or reference
  execution validation is repeated. New queries are evaluated normally.
- New adaptation targets are zero-thinking responses containing the verified
  reference SQL. Medium query difficulty is distinct from medium thinking:
  only replay contains low/medium/high thinking targets.
- Verify 219 validation records are 158 easy/61 medium/zero hard. Assert database,
  normalized schema and question disjointness across filtered splits. Save hard
  records with their original split in `hard-reserve.json`.
- Draw 56% easy/24% medium/20% screened replay by **examples**, with replacement.
  Shuffled100-draw blocks enforce that mix; replay cycles shuffled four-budget
  blocks, sampling within each budget. Input-token shares and repetitions are
  measured, not assumed to match example percentages.
- Fresh AdamW, peak 2e-5, weight decay0.01, betas 0.9/0.999, eps 1e-8, clip 1.
  Two A10 GPUs, synchronous DDP, BF16 autocast and FP32 optimizer/parameters.
  Global batch 16, microbatch 2/rank; global completion-token-mean CE through the
  existing shared backward core. Prompt/padding labels are masked.
- Count all nonpadding prompt+assistant+true-EOS input tokens per presentation,
  once across ranks. The additional-token counter starts at zero, not SFT-1's
  previous 8M. Warm up linearly for 180K tokens, then cosine decay to 6M.
- Save the first full optimizer update crossing each 500K boundary. The final
  update fits inside6M; a small unused allowance is preferable to exceeding it.
  Resume preserves optimizer, per-rank RNG, source/repetition counters and plan.
- Greedy 219 target / 128 archived evaluation every 500K; n8 T1 target validation
  every 1M. If the best checkpoint falls between1M evaluations, sample its missing
  validation arm after selection. All new-domain evaluation is easy/medium only.
- Select the best completely scored greedy target validation result, choosing
  the earliest checkpoint on ties. Immediately stop on nonfinite loss/gradients;
  stop after three consecutive greedy checks at least 2 pp below best. This
  deterioration threshold is a preregistered heuristic, not a significance test.
- Stop training early enough to reserve 15 minutes for final evaluation/reporting.
  Final profile compares SFT-2 best and SFT-3 best on identical 128 GRPO-exclusive
  records (90 easy/38 medium), n8 T1, zero thinking, binary native MySQL rewards.
  This stratified diagnostic is deliberately richer in medium than the pool.

## Code and logging

`prepare.py` freezes filtered inputs/panels and `planning.py` freezes draws and
the token schedule. `worker.py` reuses SFT-2's tested collation and shared DDP
core. `train.py` hosts torchrun and smoke checks. `export.py` retains the native
Qwen3-compatible conversion and prefix parity. `inference.py` retains vLLM 0.11
KV/prefix caching, chunked prefill,64 active sequences, 4096 context and 1536
response cap. Two independent inference replicas fit this small model.

`evaluate.py` reuses SFT-2's SQL parsing, budget scoring, pass@k estimator and
historical archive judge. Native reward queries use the unchanged deployed
verifier and are cached by exact request. Infrastructure-unavailable rewards
remain unknown; they are not silently turned into zero. `report.py` writes
paired forgetting transitions, matched cohorts, unknown-outcome bounds, curves,
checkpoint selection and `Takeaways.md`. W&B is disabled; all logs persist.

Persistent root in `rl-exp` / volume `sqlgen-sft-data`:

`/vol/sft/easy_medium_curriculum/sft3-20261228-v1/`

- Filtered JSONs, reused tokenized pools, difficulty bins, hard reserve,
  `manifest.json`, `split-id-index.json`, frozen plans/statistics.
- `epoch-N/checkpoint.pt`, `history.jsonl`, `result.json`, GPU allocations;
  `best.pt` and checksum-bound `best.json`.
  The legacy `epoch-N` names denote 500K-token checkpoint segments, not full
  passes over the replacement-sampled dataset.
- `evaluation-N/{eval,selected,profile}/`: raw generation batches, rollout
  records, native judgment caches, metrics, throughput/latency and parity.
- Token-wise training/validation curves, paired analysis, summary, state,
  implementation hashes, final report. Local exports go in `results/`.

SFT-1/SFT-2 validation predictions are reused only from the identical frozen
219 target and128 archived prompts. The new128-prompt GRPO profile is generated
for both checkpoints. All baseline references are retained in the manifest.

## Reproduction and checks

Local Python 3.13 project environment; training uses the existing locked
Torch 2.10/CUDA12.8 image. Inference uses the existing vLLM 0.11/Python 3.12 image.

```sh
python -m unittest tests.test_sft3_planning tests.test_sft2_planning tests.test_sft2_completion tests.test_ddp_parts_ab
python -m compileall -q SFT/easy_medium_curriculum
modal run --profile rl-exp --env main --detach -m SFT.easy_medium_curriculum.run
```

All 23 initial combined tests passed on 2026-12-28, including actual two-rank Gloo gradient equality.
The sandbox initially blocked Gloo loopback binding; the identical test command
passed with authorized local networking. Modules compile; `git diff --check`
passed. Actual single-GPU/NCCL smoke gates run before training and persist their
own loss, memory, rank-identity and saved-tensor checks.

## Interpretation limits

One seed, a small replay subset and finite fixtures cannot establish universal
SQL correctness or causally isolate curriculum effects. Conditional historical
replay judgments and incomplete historical pretraining overlap coverage remain
explicit limitations. Do not infer improved SQL accuracy from smoke probes.

## Actual launch

[Modal run](https://modal.com/apps/rl-exp/main/ap-ZCNZUy4ufWcbYRR5n0NDI8),
coordinator `fc-01MAY856V3ED51X3H4QF0E7721`. Cloud start: 2026-12-28
17:26:50 IST; hard deadline: 18:56:50 IST. Actual smoke checks passed.

Verified filtered records: adaptation **1,017** (911 easy / 106 medium),
GRPO-exclusive **742** (696 easy / 46 medium), validation **219**
(158 easy / 61 medium), replay **155**, hard reserve **505**
(341 adaptation / 164 GRPO). The frozen plan contains **5,999,922** input
tokens and **641** optimizer updates if no early stop occurs.

The additional checkpoint-selection regression also passed; the expanded
SFT-3 test module contains seven passing cases. Together with the reused checks,
25 distinct regression cases have passed. Final checkpoint/repetition/source
audits are performed with `modal run --profile rl-exp --env main -m
SFT.easy_medium_curriculum.audit` after the coordinator finishes.

## Completed result

All 5,999,922 planned additional input tokens were trained (641 updates).
The selected checkpoint is segment 8, after 4,003,506 input tokens; the6M
endpoint tied its greedy score and the earlier checkpoint won the declared
tie-break. Best checkpoint: `/vol/sft/easy_medium_curriculum/sft3-20261228-v1/best.pt`.

On all219 eligible validation questions, selected SFT-3 greedy accuracy was
15.07% (33/219), versus SFT-2's12.33%. Sampled
pass@1/4/8 was 7.99% / 14.62% / 17.35%.
The identical128-prompt GRPO profile improved from13/128 mixed groups
(10.16%) to18/128 (14.06%), with108/128
SFT-3 groups still all wrong. This does not justify a broad GRPO launch.
No GRPO was started. Detailed comparisons, uncertainty and example errors are
in [Takeaways.md](Takeaways.md) and `results/`.

The final CPU audit initially matched the metadata file `epoch-plans.json` as
a checkpoint. Discovery now accepts numeric directories only; a focused
regression covers metadata exclusion and numeric sorting. No model generation
or training was repeated for this reporting correction.
