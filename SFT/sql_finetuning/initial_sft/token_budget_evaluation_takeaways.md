# Continuing Muon SFT from 8.192M to 16.384M tokens

More training improved zero-thinking matches on these small panels and reduced high-thinking matches. A lower loss or a larger token budget did not ensure better SQL at every requested budget.

## Question

Would more training improve SQL execution on previously seen and held-out questions?

## Prediction

The undertraining hypothesis predicted gains on both panels.

## Controlled settings

| Setting | Value |
| --- | --- |
| Starting trajectory | Same selected Muon 32K run with zero hidden decay |
| Checkpoints | Update 248: 8,192,034 tokens; update 496: 16,384,438 tokens |
| LR schedule | Same fixed 32,768,000-token horizon; no warmup restart |
| Training questions | Same 50 seen-question panel |
| Development questions | 50 previously scored questions, sampled with seed 42 |
| Instructions / generation | Zero and high; greedy; 1,536 new tokens maximum |
| Correctness / adherence | Same populated fixtures and original reasoning caps |

## Measured results

Each cell reports counts out of 50 in earlier → later checkpoint order. A gain is a previously incorrect answer becoming correct.

| Split | Thinking | SQL correct | Length adherent | Gains | Regressions |
| --- | --- | --- | --- | ---: | ---: |
| Train | Zero | 25 → 30 | 49 → 49 | 8 | 3 |
| Train | High | 25 → 23 | 48 → 50 | 4 | 6 |
| Development | Zero | 17 → 21 | 47 → 50 | 8 | 4 |
| Development | High | 19 → 16 | 50 → 49 | 5 | 8 |

[Generation run](https://modal.com/apps/ansh251/main/ap-5REz34vqpZYuAVoDRJLjOH) · [MySQL scoring run](https://modal.com/apps/ansh251/main/ap-BX3Ys2j2slcRJJvOdb8HSx)

## Explanation

Continuation improved zero-thinking accuracy on both panels. High-thinking
accuracy declined on both despite near-perfect length adherence. The recovered
validation loss fell from 0.647562 to 0.535825 over the same trajectory, so lower
reference-token loss did not guarantee better high-thinking SQL accuracy.

## Limitations

These small panels and one trajectory cannot establish a general effect of
training length. Each question has one populated fixture, and only zero/high
were compared. The actual stops are 8,192,034 and 16,384,438 input tokens; the
rounded 8.192M/16.384M names do not imply exact token counts.

## Next experiment

Inspect the eight high-thinking development regressions against the earlier answers to distinguish execution failures from changed results before increasing the training budget again.
