# Eight-million-token Qwen SQL fine-tune

## Question

How does assistant-token loss change when the pretrained model learns from the refreshed Qwen SQL targets and schema-based abstentions?

## Prediction

The working expectation was decreasing loss on a fixed held-out SQL slice. The sampler targeted a 95% SQL share by example.

## Controlled settings

One A10, seed 42, 32,768 non-padding tokens per update, 3% warmup and cosine decay over 8M tokens. Muon peaked at 0.00424264 with zero hidden-matrix decay. Companion AdamW peaked at 0.000424264 with 0.01 decay on eligible parameters. SQL came exclusively from qwen-coder7b-full-c200/tokenized. Abstentions came from the existing tokenized abstention buckets. Both are under sft/sft-prep-20261206-v1 on sqlgen-sft-data.

## Measured results

Training finished at update 244 with 8,000,105 tokens. SQL contributed 37,853 examples and 7,672,187 tokens. Abstention contributed 1,971 examples and 327,918 tokens. Fixed low-budget SQL validation loss was 2.321 after update one and 0.113 at completion. The checkpoint is sft/runs/qwen-c200-muon-8m-20261213-v1/latest.pt on sqlgen-sft-data. [W&B history](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-sql-finetuning/runs/mdforrws) · [Modal training run](https://modal.com/apps/ansh251/main/ap-DwSsKMvTLGsoNHV73hgpeB)

## Explanation

The model assigned increasing probability to the held-out reference responses. SQL examples were longer on average, so they contributed a larger share of tokens than examples.

## Limitations

Validation covered eight low-budget SQL examples and one seed. Training used whole examples, crossing the requested budget by 105 tokens. The previous checkpoint used a different schedule and target mixture, limiting direct comparison.

## Next experiment

Evaluate generated SQL on held-out MySQL fixtures, reasoning-length adherence by budget, and correct abstention on held-out schema mismatches.
