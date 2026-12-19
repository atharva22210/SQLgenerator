# Cross-entropy on the fixed verified dataset

## Question

Can the original 50M SFT student improve by training directly on its own
verified pass@3 answers? How does this compare with the earlier run that
used forward KL from a frozen reference-conditioned teacher on the same
accepted rows?

## Prediction

Cross-entropy directly rewards the saved answer tokens, including tags and
EOS. It may preserve formatting better than the reference-conditioned
teacher did. Any SQL accuracy gain is an empirical question because the
verified answers already came from the starting model.

## Controlled settings

Both runs started from the same 50M SFT checkpoint and used the same
dataset checksum, context eligibility filter, seed, example order, Muon and
AdamW companion settings, learning-rate schedule, and batch size. Both
consumed 12,068 distinct examples and 2,000,097 student input tokens in
122 updates. Cross-entropy used the ordinary prompt and the saved answer
tokens, with no teacher or reference SQL in the student prompt. The
dataset was reused without new generation.

The original student, forward-KL checkpoint, and cross-entropy checkpoint
were scored on the same original SFT queries with the same MySQL judge.
The 576 paired zero-budget prompts remain a separate panel.

## Measured results

| Budget | Baseline SQL correct | Forward KL | Cross-entropy |
|---|---:|---:|---:|
| Low | 967/1,343 | 919/1,343 | 981/1,343 |
| Medium | 566/973 | 528/973 | 593/973 |
| High | 336/745 | 312/745 | 366/745 |
| Main panel | 1,869/3,061 (61.06%) | 1,759/3,061 (57.46%) | 1,940/3,061 (63.38%) |
| Zero, separate panel | 324/576 (56.25%) | 346/576 (60.07%) | 351/576 (60.94%) |

| Metric on the main panel | Baseline | Forward KL | Cross-entropy |
|---|---:|---:|---:|
| Format adherence | 3,031/3,061 | 2,927/3,061 | 3,035/3,061 |
| Length adherence | 2,824/3,061 | 2,607/3,061 | 2,857/3,061 |
| Responses ending at the output limit | 30 | 104 | 25 |

Cross-entropy training took 1 min 58 sec and peaked at 2.66 GiB allocated
on an A10. The evaluation stage took 10 min 56 sec, including generation,
CPU scoring, and checkpoint preparation. The end-to-end run took 13 min 01 sec.
[Full matched results](fixed-cross-entropy-results.json) ·
[Modal run](https://modal.com/apps/ansh251/main/ap-WqF7VK9HhPAG7nrphPNwzH)

![Training loss on the matched verified answers](training-loss.png)

These are separate training objectives on the same examples. Each panel
shows 122 updates, with a trailing ten-update mean. Compare downstream
[execution accuracy](execution.png) to decide which target helped.

## Explanation

Cross-entropy added 71 correct main-panel queries over the original SFT
checkpoint and 181 over forward KL. It improved SQL execution at every
budget and retained the original student's format and length performance
overall. The shared dataset therefore can support a measured gain in this
configuration. Changing the targets from the reference-conditioned
teacher's probabilities to the verified answer tokens changes the outcome
substantially.

## Limitations

This comparison isolates the two tested training objectives as implemented.
It does not separate the effect of teacher prompt design from forward KL
in general. The scores cover one seed and one evaluation fixture per
question. The verifier supports the SQL result on that fixture without
certifying the explanation or query equivalence on every possible database.

## Follow-up and open question

The [second round](RoundTwoTakeaways.md) used this checkpoint to collect
fresh verified responses. Collection stopped before training. A repeat
seed of the original run would address a different question, namely how
stable the first gain is.
