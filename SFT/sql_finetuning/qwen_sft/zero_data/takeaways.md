# Qwen zero-thinking training targets

## Question

Can we restore direct-answer supervision using fresh teacher SQL for the
original training question IDs? The first Qwen release generated one reasoning
variant per question. The original corpus also included a direct-answer
variant, and the first Qwen job did not select those rows.

## Prediction

We expected a zero-budget prompt to yield a single direct SQL query for most
questions. No numerical acceptance-rate prediction was recorded.

## Controlled settings

Generate from the schema and question for each of 39,759 original zero-budget
training IDs. Use Qwen2.5-Coder-7B-Instruct revision
`c03e6d358207e414f1eca0bb1891e29f1db0e242`, vLLM 0.11.0, one L4, temperature
zero, 128 active sequences and batches of 400 after the 16-row smoke. Retry
only rejected generations with a stricter prompt and higher output ceiling.
Tokenize the final direct answers with the student tokenizer and supervise the
assistant body and EOS.

## Measured results

The smoke accepted 16 of 16 answers. The full first pass attempted all
39,759 rows in 3,701 seconds and accepted 39,663. Targeted retries recovered
91 of the 96 exclusions. The v2 release verified **39,754 zero-budget
training rows**, plus the 39,659 existing training traces and all 3,061
validation rows. Every persisted shard was checksum-verified. The five
remaining IDs are in `zero-exclusions.json`. [Generation](https://modal.com/apps/ansh251/main/ap-Jo1dpjUDCjUCzO7Ev5dkUK) · [Retry](https://modal.com/apps/ansh251/main/ap-bMWW7qjGpEsD2mePtaAskL) · [Verified release](https://modal.com/apps/ansh251/main/ap-sp9WCmsj7RmA7B6Y7Clthq)

## Explanation

A small targeted retry closed most of the coverage gap without repeating the
full generation run. The resulting training release pairs direct and traced
answers where both passed preprocessing.

## Limitations

Verification covered response format, parsing, tokenization and loss masks.
It did not establish MySQL execution or semantic agreement for the new
training targets. The first automatic retry launcher failed at import and a
direct detached invocation completed the retry.

## Next experiment

Restore the planned 25% direct-answer share within SQL and test execution on
both original and zero-thinking instructions. The release is stored under
`sft/sft-prep-20261206-v1/qwen_teacher/qwen-coder7b-full-c200-plus-zero-v2/tokenized`
on `sqlgen-sft-data`.
