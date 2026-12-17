# Preparing direct SQL answers for zero-thinking training

This step produced training data. It did not train our model. The verified
release added 39,754 Qwen-written SQL-only answers.

## Question

Can we restore the direct-answer targets omitted by the first Qwen reasoning
release, while keeping the original training question IDs?

## Prediction

We expected most zero-thinking requests to produce one direct SQL query. No
numerical acceptance-rate prediction was recorded.

## Controlled settings

| Setting | Value |
| --- | --- |
| Generator | Frozen Qwen2.5-Coder-7B-Instruct |
| Revision | `c03e6d358207e414f1eca0bb1891e29f1db0e242` |
| Generator input | Schema and question; no original answer or fixture data |
| Requested output | One read-only SQL query, without reasoning |
| Training question IDs attempted | 39,759 |
| First-pass decoding | Temperature 0; vLLM 0.11.0; one L4 |
| Concurrency / batch | 128 sequences; batches of 400 after a 16-row smoke |
| Recovery | Retry rejected outputs only, with stricter instructions and a higher output cap |
| Final tokenization | Student tokenizer; assistant response and EOS supervised |

## Measured results

| Check | Result |
| --- | ---: |
| Initial smoke accepted | 16/16 |
| First-pass accepted | 39,663/39,759 |
| First-pass elapsed time | 3,701 seconds |
| Rejected outputs recovered by retries | 91/96 |
| Final accepted direct-answer training rows | 39,754 |
| Existing reasoning training rows retained | 39,659 |
| Existing validation rows retained | 3,061 |
| IDs still excluded | 5 |

Every published shard passed checksum verification. The remaining exclusions
are recorded in `zero-exclusions.json`.

## Explanation

Targeted retries recovered almost all rejected outputs without repeating the
whole generation job. The release now supports both direct-answer and reasoning
supervision where each question's targets passed preprocessing.

## Limitations

Acceptance checked completion format, SQL parsing, tokenization and loss masks.
It did not establish MySQL result agreement or semantic correctness. The first
automatic retry launcher failed at import; a direct detached run completed recovery.

## Next experiment

Train a fresh model with direct answers on 25% of SQL draws, then compare it with
the reasoning-only run on the same prompts. See [the 8M rerun](../zero_8m/takeaways.md).

## Sources

Release: `sft/sft-prep-20261206-v1/qwen_teacher/qwen-coder7b-full-c200-plus-zero-v2/tokenized`
on `ansh251/main/sqlgen-sft-data`.
[Generation](https://modal.com/apps/ansh251/main/ap-Jo1dpjUDCjUCzO7Ev5dkUK),
[retry](https://modal.com/apps/ansh251/main/ap-bMWW7qjGpEsD2mePtaAskL),
[release verification](https://modal.com/apps/ansh251/main/ap-sp9WCmsj7RmA7B6Y7Clthq).
