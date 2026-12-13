# Restoring direct SQL answers in mixture B

## Question and prediction

Does restoring the planned direct-answer share let the model answer with a zero-thinking prompt while preserving SQL execution accuracy? No numerical prediction was recorded.

## Controlled settings

Train from the same pretrained initializer for 8M non-padding tokens with seed 42, Muon, and a 32,768-token batch target. Sample 95% SQL and 5% abstention by example. Draw 25% of SQL examples from the Qwen zero-thinking pool. Compare identical MySQL fixtures and original prompts with the trace-only checkpoint. Sample 192 questions per original budget with seed 42 and issue an additional zero prompt on each.

## Measured results

Training reached update 244 and 8,000,121 tokens. It drew 41,575 SQL examples and 2,138 abstentions. The SQL draws included 10,339 direct answers. MySQL result matches on the original panel rose from 1,832/3,061 to 1,889/3,061. On the paired subset, zero matched 343/576 and the original prompts matched 335/576. Zero gained 70 matches and lost 62.

[Training run](https://modal.com/apps/ansh251/main/ap-wyfAN8lwEdlmtXZDRoQxsH) · [Evaluation run](https://modal.com/apps/ansh251/main/ap-1XK2Vu9lRpuxINUXQGjals)

The original validation panel rose from 1,832/3,061 (59.85%) with trace-only
SQL to 1,889/3,061 (61.71%) after the direct-answer share was restored. On the
same 576 questions, the new checkpoint matched 343 gold results under the
zero instruction and 335 under the original instructions. Zero gained 70 and
lost 62. The paired panel uses 192 frozen IDs per original budget.

## Explanation and limitations

Execution accuracy improved in all three original prompt groups. On the balanced paired subset, zero and the original instructions scored within 1.4 percentage points while changing 132 individual verdicts. The run used one training seed. vLLM failed during startup decoding, so the evaluation used cached batched Transformers. SQL execution agreement on one fixture is an incomplete measure of query equivalence.

## Next experiment

Use the same checkpoint budget and frozen scoring panel to compare the planned data mixtures.
