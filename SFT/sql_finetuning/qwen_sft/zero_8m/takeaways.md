# Training with direct SQL answers as well as reasoning

Restoring direct-answer supervision improved historical SQL accuracy in this
single run. Zero-thinking answers were about as accurate as the original
instructions on the matched question subset.

## Question

Does adding zero-thinking training targets help our model answer directly while
preserving correctness on the original reasoning prompts?

## Prediction

Direct-answer supervision was expected to restore zero-thinking behavior. No
numerical accuracy prediction was recorded.

## Controlled settings

| Setting | Reasoning-only reference | New mixture B run |
| --- | --- | --- |
| Starting weights | Same pretrained model | Same pretrained model; fresh training |
| SQL / abstention draws | 95% / 5% by example | Unchanged |
| Direct answers within SQL draws | 0% | 25% |
| Training budget / batch | 8M input tokens / 32,768 target | Unchanged |
| Optimizer / seed | Same Muon recipe / 42 | Unchanged |
| Evaluation | Greedy, 1,536-token cap, matching MySQL fixtures | Same original prompts plus 576 zero prompts |

The zero prompts reuse 192 frozen questions per original reasoning group.
They are not 576 new independent questions beyond the paired subset.

## Measured results

| Historical original validation panel | Reasoning only | With direct-answer targets |
| --- | ---: | ---: |
| Matching SQL results | 1,832/3,061 | 1,889/3,061 |
| Accuracy | 59.85% | 61.71% |

| Same 576 questions, new checkpoint | Correct | Accuracy |
| --- | ---: | ---: |
| Original budget instructions | 335/576 | 58.16% |
| Zero-thinking instructions | 343/576 | 59.55% |

Switching these prompts to zero fixed 70 answers and broke 62. Training completed
244 updates and 8,000,121 input tokens: 41,575 SQL draws, including 10,339 direct
answers, and 2,138 abstention draws.

## Explanation

The original-panel gain was 57 answers, or 1.86 percentage points. Direct-answer
training was compatible with improved reasoning-prompt accuracy in this run.
The small net difference on the paired panel hides 132 changed verdicts; zero
and reasoning did not succeed on exactly the same questions.

## Limitations

One training seed does not establish a reliable effect size. vLLM failed during
startup checks, so these historical results used cached batched Transformers.
Later matched-engine reports use a newer judge and must not be compared directly
with the 61.71% rate here. One fixture cannot prove general SQL equivalence.

## Next experiment

Use this mixture B as the reference for [the A/B/C comparison](../abc/takeaways.md),
keeping initialization, total input tokens and evaluation fixed.

## Sources

[Data preparation](../zero_data/takeaways.md),
[training](https://modal.com/apps/ansh251/main/ap-wyfAN8lwEdlmtXZDRoQxsH),
[evaluation](https://modal.com/apps/ansh251/main/ap-1XK2Vu9lRpuxINUXQGjals).
