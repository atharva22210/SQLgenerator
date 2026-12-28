# Original Qwen 0.5B on the frozen RL dataset

This is an inference-only baseline using
[Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct),
pinned at `ea3f2471cf1b1f0db85067f1ef93848e38e88c25`. It does not use any
locally distilled or fine-tuned Qwen checkpoint.

The comparison reuses all **219 validation prompts** and the exact **64
GRPO-exclusive profile prompts** from SFT-2. Validation has one greedy response
and eight temperature-1 samples per question; the profile has eight samples.
There are 502 prompt groups and 2,483 total responses. References and fixture
contents are not added to model input.

Recover the unchanged user text from the custom BPE prompt, then use Qwen's
own tokenizer and chat template. Add the frozen SQL-only system instruction
from `common.py`. Do not pass the native 50M tokenizer IDs to Qwen or require
it to learn the project's custom budget/output tags.

Use one Modal A10 and the existing vLLM 0.11.0 image: BF16, 64 active sequences,
prefix caching, chunked prefill and a bounded 65,536-token KV pool. Greedy uses
T=0; sampling uses T=1, top_p=1 and top_k=-1. The context limit is 4,096 Qwen
tokens with up to 1,536 response tokens. Native EOS IDs come from the pinned
Qwen generation configuration. All prompts fit, with no context exclusions.

`score.py` calls the same deployed, SELECT-only native MySQL verifier. Strict
raw scoring is retained alongside a separate diagnostic that removes one
whole-response Markdown SQL fence. It does not repair SQL, extract a preferred
answer from prose, or consult the reference. Existing cached references and
completed request-matched judgments are reused. Unknown verification outcomes
remain unknown; pass@k denominators and full-population bounds are explicit.

The five focused protocol tests pass and all new modules compile. No dataset,
existing checkpoint, tokenizer, training configuration or sandbox policy is
modified. There are no optimizer updates, JEV calls or training-answer generation.

Launch/resume with the configured `rl-exp` profile:

```sh
modal run --detach --profile rl-exp -m RL.qwen05b_baseline.run::main
```

The CPU coordinator is submitted with `.spawn()` and owns preparation, GPU
inference and CPU scoring. The printed function-call ID and app link support
monitoring after the local command exits. Generation and scoring persist
complete batches; a rerun reuses them. GPU idle timeout is two seconds.

Artifacts are on `sqlgen-sft-data` in workspace `rl-exp`:
`/vol/rl_experiments/qwen05b-native-20261228-v1/`.
See `manifest.json`, `panel.json`, `generation/`, `scoring/`, `rollouts.jsonl`,
`metrics.json`, `state.json` and `Takeaways.md`.

Use this as a model-capability baseline, not proof of intrinsic dataset
difficulty. Compared with the native 50M model, model size, pretraining,
instruction tuning, tokenization and prompt conventions differ. Public
benchmark overlap in Qwen's training is unknown. Equal token limits across
tokenizers do not imply equal byte limits. Fixture-result equality remains
an execution proxy rather than universal semantic correctness.
