# Qwen mixture comparison at 8M input tokens

## Question

How do SQL-only training and added chat affect SQL execution accuracy compared with the 95/5 SQL and abstention mixture?

## Prediction

No numerical accuracy prediction was recorded. The working hypothesis was that chat draws would reduce SQL exposure at a fixed input-token budget.

## Controlled settings

All three runs used the same pretrained initializer, Qwen SQL release, 8M non-padding input token budget, seed 42, 32,768-token batch target and Muon settings. The Muon peak was 0.00424264
with zero hidden-matrix decay. Companion AdamW peaked at 0.000424264 with
0.01 decay on the decayed groups. Learning rates warmed up for 3% of the
token budget and followed cosine decay thereafter. Direct-answer examples accounted for 25% of SQL draws. Mixture A used 100% SQL. B used 95% SQL and 5% abstention. C used 80.75% SQL, 4.25% abstention and 15% chat by example. C drew from 5,000 frozen chat training examples. The same prompt IDs, gold queries and populated MySQL fixtures were used for all checkpoints.

## Measured results

| Mixture | Original prompts correct | Zero prompts correct | Matching original prompts correct |
|---|---:|---:|---:|
| A | 1,878/3,061 | 333/576 | 332/576 |
| B | 1,889/3,061 | 343/576 | 335/576 |
| C | 1,603/3,061 | 297/576 | 279/576 |

The logged histories give the actual exposure by source. Direct answers are
included in SQL totals.

| Mixture | SQL examples | Abstention examples | Chat examples | SQL input tokens | Abstention input tokens | Chat input tokens |
|---|---:|---:|---:|---:|---:|---:|
| A | 43,529 | 0 | 0 | 8,000,050 | 0 | 0 |
| B | 41,575 | 2,138 | 0 | 7,645,104 | 355,017 | 0 |
| C | 21,563 | 1,149 | 4,047 | 3,963,861 | 189,250 | 3,847,941 |

A completed at 8,000,050 input tokens and C at 8,001,052. Switching to zero on the paired subset fixed 65 answers and broke 64 for A. It fixed 78 and broke 60 for C. [A and C](https://modal.com/apps/ansh251/main/ap-rz6Wntzpx8n6pSDCCry0FY) · [B](https://modal.com/apps/ansh251/main/ap-1XK2Vu9lRpuxINUXQGjals)

## Explanation

A and B differ by 11 correct answers on the original panel. C had 286 fewer correct answers than B. C used 15.12% of its examples and 48.09% of its input tokens on chat. It processed about 52% as many SQL tokens as B. That supports reduced SQL exposure as one explanation, alongside possible effects of optimizing on chat targets.

## Limitations

This is a single-seed comparison of SQL execution. The experiment did not measure whether C improved chat or whether B improved abstention. SQL execution agreement on one fixture is an incomplete measure of query equivalence.

## Next experiment

Use a matched before-and-after evaluation for the planned forgetting experiment.
