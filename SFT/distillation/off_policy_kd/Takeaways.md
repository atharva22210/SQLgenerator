# D2 off-policy distillation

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

Evaluation initially stopped on reuse of a MySQL temporary data directory;
the scorer now gives every invocation its own directory and socket and closes
the server on failure. Two real sequential worker checks verified startup and
cleanup. Sampled malformed SQL also triggered an internal SQLGlot
`AttributeError`; this is now recorded as a failed candidate, scoped to candidate
validation, rather than aborting the panel. Completed scoring shards are reused.
The initializer greedy and pass@4 scoring have completed; D2 generation/scoring
is running. **D2 quality results are still pending.** Current evaluation app:
[Modal evaluation resume](https://modal.com/apps/ansh251/main/ap-wl3QXRkK2ptjoUGkGOhGO3).

The fingerprint-verified real student tokenizer (32,768 entries) and pinned
Qwen tokenizer (151,665 entries, revision
`c03e6d358207e414f1eca0bb1891e29f1db0e242`) passed three CPU-only representative
pairing checks: zero SQL, low SQL including split Unicode bytes, and low
abstention. Each had full completion coverage. The explicit vocabulary mapping
contains 24,996 entries including the semantic EOS alias. This is vocabulary
entry overlap, not teacher probability mass or whole-dataset coverage.
See [verification artifact](validation/tokenizer-compatibility.json).

Evaluation is restricted to SQL execution accuracy, separate format/length
adherence, reasoning median/p90, abstention correctness proxy/false abstention,
and paired correctness transitions versus the selected initializer. SQL pass@4 was additionally requested: four sampled candidates at temperature
0.8/top-p 0.95/seed 42, scored by any completed execution-correct candidate. No
strict score or training-loss diagnostic is included in evaluation reports.

## Explanation

Tests establish boundary/gradient/resume invariants for the implementation.
The GPU pilot and completed screen establish memory fit and finite optimization
for this configuration. They do not establish teacher competence or quality
improvement; that requires the paired evaluation.

## Limitations

The matched GOLD term operates on subprobabilities and may be negative; the
overall hybrid loss is not exact KL over the original vocabularies. Teacher
prompting differs from the student's native role format. The representative tokenizer check does not cover the entire dataset; a real
quality comparison is still required before any improvement claim.

## Next experiment

Finish the saved 2M snapshot's paired evaluation, including sampled SQL pass@4,
and inspect correctness transitions and behavioral retention before continuing.
