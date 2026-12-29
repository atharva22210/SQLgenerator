# Can PyTorch reproduce vLLM rollouts?

**Decision** — Proceed to Experiment 1 with the current BF16 setup. For **7,439 of 7,675 generated tokens (96.93%)**, the trainer assigned a probability within 5% of vLLM’s. That’s a reasonable starting point for RL, even though the p99 absolute log-probability error of 0.07608 exceeded our 0.05 target.

**Prediction** — Exact mapping, small BF16 differences and ratios near one.

**Controlled settings** — [Protocol](README.md) · [Modal run](https://modal.com/apps/rl-exp/main/ap-rOOCY6XkWcjly5OkZ08TQG) · 29 Dec 2026 · 16 training prompts × 4 responses · 7,675 tokens · no updates. Both stages used A10 after the L4 stayed queued. vLLM used BF16 weights. Native and HF used BF16 autocast with FP32 weights. Successful generation took 83.1 s and scoring 4.9 s, excluding queue time and failed attempts.

## 1. Did the export preserve SFT-1?

| Check | Measured |
|---|---:|
| Exported tensors verified, including scaled output head | 168/168 |
| Missing or unexpected weights | 0 |
| Matching configuration fields | 14/14 |
| Tokenizer / model vocabulary size | 32,768 / 32,768 |
| EOS ID | 0 |

The Qwen3 implementation runs our custom SFT-1 weights. All tensor transformations matched exactly before BF16 casting. Both engines consumed the same archived IDs.

## 2. Where do predictions diverge?

| Per generated token | Native / HF | HF / vLLM | Native / vLLM |
|---|---:|---:|---:|
| Mean / max absolute logit error | 0.0163 / 0.375 | N/A | N/A |
| Top-1 agreement | 99.78% | 99.70% | 99.71% |
| Top-5 overlap | 99.35% | 99.00% | 99.05% |
| Mean KL (nats) | 0.0000935 | N/A | N/A |
| Mean absolute sampled log-probability error | 0.00411 | 0.00435 | 0.00516 |
| p99 | 0.06162 | 0.06291 | 0.07608 |
| Max | 0.15685 | 0.21513 | 0.18104 |

All means were below 0.01. All p99 values exceeded 0.05, including native versus HF. The difference therefore exists even without vLLM. vLLM returned only the sampled score and top candidates, so full-distribution comparisons are unavailable for it.

## 3. Did the scorer preserve the answers?

| Check | Measured |
|---|---:|
| Exact responses | 64/64 |
| Correctly aligned targets | 7,675/7,675 |
| Prompt / padding targets | 0 / 0 |
| Generated EOS scored | 63/63 |
| Length-limited answers | 1 |

The remaining answer reached 1,536 tokens. Its final token was retained without adding EOS. This checks the replay code, not a future training loop.

## 4. How far is the trainer/sampler ratio from one?

| Token ratio | Measured |
|---|---:|
| Mean / median / population SD | 1.00013 / 1.00000 / 0.01624 |
| Min / p1 | 0.85381 / 0.94131 |
| p99 / max | 1.06023 / 1.19846 |
| Outside 0.95–1.05 | 236 (3.07%) |
| Outside 0.8–1.2 | 0 |

The mean met our target. The maximum was close to 1.2 even before training.

**Limitations** — One length-limited answer contributed 20% of all tokens. Precision, kernels and cached decoding can all affect rounding. This run cannot isolate their effects.

**Precision follow-up deferred** — Running native PyTorch and HF in FP32 might reduce their disagreement. We haven’t tested that hypothesis and won’t spend more GPU time on it now.

**Future RL experiments** — Monitor the trainer/sampler importance ratio before the first optimizer update on each fresh rollout batch, while both models still have the same weights. Use this run as the baseline. We’ll choose the summary metrics later.
