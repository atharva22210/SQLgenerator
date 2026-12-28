# Qwen2.5-Coder-0.5B-Instruct: RL dataset baseline

## Question

Does a larger, unchanged instruction-tuned code model solve our frozen RL questions more reliably than the native50M checkpoints?

## Prediction

Before measurement: native Qwen chat formatting should avoid the earlier custom-tag mismatch. Higher accuracy is plausible but is not assumed.

## Controlled settings

- Model: [Qwen/Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct), pinned revision `ea3f2471cf1b1f0db85067f1ef93848e38e88c25`. Original public weights; no training.
- Exact same219 validation questions/schemas and64 GRPO-exclusive profile prompts as SFT-2; original native50M prompt IDs are preserved as provenance.
- Qwen uses its own tokenizer and chat template. The user content is unchanged; an SQL-only system instruction is added. No reference SQL or fixture rows are inserted into model input.
- Greedy T=0 with one answer; sampled T=1/top_p=1/top_k=-1 with eight independent draws per prompt. A10 GPU, vLLM0.11.0, paged KV/prefix cache,64 active sequences and chunked prefill.
-4096-token context and1536-token response cap, measured in Qwen tokens. These caps do not represent identical byte lengths under the native50M BPE.
- Same persistent native MySQL verifier and sandbox restrictions. No reference revalidation, dataset filtering, schema retrieval, answer generation for training or weight updates.
- Strict raw scoring is the primary protocol. A separate diagnostic removes only an entire SQL Markdown fence; it never changes SQL, chooses an answer from prose, or uses the reference.

## Measured results

| Configuration | Validation greedy accuracy | Validation sampled pass@1 | pass@4 | pass@8 | Profile mixed groups |
|---|---:|---:|---:|---:|---:|
| Original50M SFT | 0.00% | 0.06% | 0.23% | 0.46% | 0.00% |
| Selected50M SFT-2 | 12.33% | 4.59% | 9.75% | 11.93% | 10.94% |
| Qwen0.5B strict | 30.59% | 22.77% | 40.42% | 48.40% | 37.50% |
| Qwen0.5B normalized | 30.59% | 23.92% | 41.42% | 48.86% | 37.50% |

Pass@k uses completely scored eight-sample groups only. Unknown verifier outcomes are reported separately and full-population bounds are stored in metrics.json; they are not converted to zero.

| Qwen arm | Difficulty | Profile groups | Mixed groups | pass@1 | pass@8 | SQL parseability |
|---|---|---:|---:|---:|---:|---:|
| strict | easy | 35 | 54.29% | 23.21% | 60.00% | 86.07% |
| strict | medium | 19 | 26.32% | 8.55% | 26.32% | 61.84% |
| strict | hard | 10 | 0.00% | 0.00% | 0.00% | 27.50% |
| normalized | easy | 35 | 54.29% | 24.64% | 60.00% | 90.71% |
| normalized | medium | 19 | 26.32% | 9.87% | 26.32% | 67.11% |
| normalized | hard | 10 | 0.00% | 0.00% | 0.00% | 62.50% |

## Explanation

A high score shows these questions are tractable for this larger pretrained model under the recorded prompt. A low score alone does not prove intrinsic dataset difficulty: model competence, SQL grounding, prompt conventions and finite-fixture scoring remain possible causes.
Wrapper-only normalization changed 149 of2483 response strings. The strict/normalized gap isolates that packaging issue without SQL repair.

## Limitations

- This is not an architecture-only comparison: model size, pretraining, instruction tuning, tokenizer and chat/system formatting differ. Possible public-benchmark pretraining overlap is unknown.
- Same question/schema populations do not imply identical token budgets across vocabularies. Truncation rates and raw outputs are retained.
- Native MySQL result equality on supplied fixtures is a correctness proxy, not a universal semantic proof. Unavailable outcomes and denominators remain explicit.
- One checkpoint, one seed and64 profiled prompts; no prompt or temperature sweep. Actual provider billing was not retrieved.

## Next experiment

Use the observed difference to decide whether grounding/curriculum work or a stronger teacher baseline is warranted. No further evaluation, data collection or training launches automatically.

## Artifacts

Workspace `rl-exp`, volume `sqlgen-sft-data`: `/vol/rl_experiments/qwen05b-native-20261228-v1`.

- `manifest.json`, `panel.json`: pinned source identities, exact native chat prompts and original50M prompt IDs.
- `generation/batch-*.json`, `generation.json`: unchanged raw completions, token IDs, EOS/length stops and cache/timing statistics.
- `scoring/*.json`, `rollouts.jsonl`, `metrics.json`: per-response native judgments, strict/normalized outcomes, histograms, difficulty statistics and missing-outcome bounds.
- `Takeaways.md`: this analysis. Existing datasets and checkpoints remain unchanged.

## Dataset interpretation from this run

The unchanged Qwen model answers **67/219 validation questions correctly greedily (30.59%)**, versus 12.33% for the selected50M SFT-2 checkpoint. Sampled validation pass@1 is 22.77% and pass@8 is 48.40%.

On exactly the same64 GRPO-exclusive prompts, Qwen produces **24/64 mixed groups (37.50%)**, versus 10.94% for SFT-2. It finds at least one correct answer for 26/64 prompts; 2 groups have eight correct answers. These64 groups have no unavailable rewards.

The dataset is therefore **challenging but tractable for this larger pretrained model**. It is not a universally zero-reward benchmark. The native50M model still has a substantial capability/domain-grounding gap. This does not prove that changing parameter count alone would close it, because pretraining and prompting also differ.

Greedy Qwen SQL is parseable in 99.54% of responses, with no greedy truncation. Its remaining failures include 87 missing-table errors, 31 missing-column errors and 30 executed result mismatches. Thus syntactic validity is much stronger than reference correctness; schema grounding remains a major bottleneck.

Code-fence normalization leaves greedy accuracy unchanged at 30.59% and raises sampled pass@1 to 23.92%. Packaging is not the main explanation for the score gap.

These results support a GRPO starting point for Qwen under the earlier mixed-group heuristic, but do not establish readiness for the50M model on the full pool. No model weights, dataset records or reward-verifier policies were changed.
