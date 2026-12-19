# Historical diagnosis of cross-tokenizer GOLD with the 50M student

This experiment tested a way to align models that split text into different
tokens. A formatting failure prevented all queries from running correctly.
Its evaluation used 576 questions per budget for zero, low and high. Keep
these measurements separate from the later [3,061-question comparison](../README.md).

## Question

Can all-example Qwen-to-student GOLD distillation improve SQL correctness while
preserving old budget and abstention behavior?

## Prediction

Fixed-prefix soft targets may improve imitation, but execution improvement and
retention are unmeasured. Old replay now depends on teacher competence because
hard-target CE is zero for every example.

## Controlled settings

See [implementation and recipe](README.md) and the
[verified initializer provenance](validation/student-initializer.json). Student initializer: `qwen-filtered-high-token-share-8m-20261215-v1`
(8,000,025 training tokens), selected by the user. Frozen Qwen 7B, unchanged
student BPE, fixed responses, 85/15 high/old input tokens and the same 7,454
accepted high TRAIN examples as that checkpoint. Matched-forward plus unmatched
GOLD loss, temperature 1, EOS included, and the existing evaluation panel.

## Measured results

The 2M-token screen completed **2,000,096 additional input tokens in 61
updates**. Loss and gradient norms remained finite throughout. The latest full
repository suite ran **318 tests successfully, with one CUDA-only skip**.
The bounded two-update A10 pilot previously completed at 65,695 input tokens
with finite loss/gradients and no teacher gradients.
See [pilot measurements](validation/gpu-pilot.json).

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

Format adherence was zero in every group. Both abstention groups scored zero
on the abstention proxy. The full panel had 2,328 prompts. The final evaluation
used greedy decoding. Sampled pass@4 was skipped for the trained checkpoint.
[Starting checkpoint metrics](baseline-greedy-results.json) ·
[Final checkpoint metrics](full-greedy-results.json) ·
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
different continuations get paired. See [the merge and loss code](gold_reference.py).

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
[Tokenizer checks](validation/tokenizer-compatibility.json)

## Next experiment

Use the [shared-tokenizer Qwen and 50M experiment guide](../README.md).
The Qwen pair lets us change prefix source and KL direction independently.
The 50M experiments compare predictions within our existing tokenizer.
