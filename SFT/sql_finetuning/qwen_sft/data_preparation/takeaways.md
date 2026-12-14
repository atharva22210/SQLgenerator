# Qwen SQL data preparation

The published release contains **79,413 answerable SQL training rows** and
**3,061 original SQL validation rows**. The frozen evaluation panel adds
576 zero-thinking prompt variants to those existing validation questions.

## Question and prediction

Can a Qwen teacher refresh the supplied SQL targets, and can we restore
direct-answer supervision on the same training IDs? We expected a prompt
that asks for SQL only to yield one direct query for most inputs. No
numerical acceptance prediction was recorded.

## Controlled settings

The teacher was Qwen2.5-Coder-7B-Instruct revision
`c03e6d358207e414f1eca0bb1891e29f1db0e242`. For each source reasoning row,
the original label selected one teacher instruction. Low targeted 1–2
sentences, medium 3–5, and high 6–10 where warranted. Published budget
labels used trace length measured with the student tokenizer. The
zero-thinking pass prompted the same model with schema and question only,
at temperature zero, on one L4 with vLLM 0.11.0, 128 active sequences, and
400 questions per submitted batch after a 16-question smoke.

## Measured results

| Step | Training rows | Validation rows | What changed |
|---|---:|---:|---|
| Original Gretel-derived release | 79,508 | 9,073 | Usually a direct answer and one supplied trace per question |
| Qwen reasoning tasks | 39,749 | 4,535 | One Qwen task per source ID with a supplied trace |
| Retained Qwen reasoning rows | 39,659 | 3,061 | Validation required result agreement with source gold |
| Qwen zero pass and retry | 39,754 | — | Fresh direct SQL for 39,759 training IDs, with five exclusions |
| **Combined Qwen release** | **79,413** | **3,061** | Direct and traced training targets |

| Published SQL budget | Train | Validation | Reasoning tokens |
|---|---:|---:|---:|
| Zero | 39,754 | — | 0 |
| Low | 13,341 | 1,343 | 8–55 |
| Medium | 13,208 | 973 | 56–79 |
| High | 13,110 | 745 | 80–465, with a 512-token ceiling |

The first zero pass accepted 39,663 responses in 3,701 seconds. Retrying only
the 96 exclusions recovered 91 more. The separate abstention pool contains
9,000 train examples and 900 validation examples. It has one zero, low, and
medium variant per source question.

The frozen evaluation panel contains **3,637 tokenized prompts**. It includes
the 3,061 original prompts and 192 zero variants sampled from each original
budget group with seed 42. Each zero variant reuses its original question,
schema, gold SQL, and populated fixture. The gold SQL and inserted fixture
values are used only for scoring.

## Explanation

The original splits had 39,759 unique training questions and 4,538
validation questions. The first Qwen run produced only reasoning targets.
Regenerating the direct targets restored the intended zero-thinking
training option without requiring another pass over the reasoning rows.

## Limitations

The zero release verified format, SQL parsing, loss masks, and shard
checksums. It did not measure result agreement for the new training SQL.
Validation filtering can discard a rewrite that corrects noisy source
gold. Five IDs still failed after retry. The first retry launcher failed at
import, and a direct detached invocation completed recovery.

## Next experiment and sources

Use the published train release and frozen evaluation panel for the
[mixture comparison](../mixture_comparison/takeaways.md). Both are on
`sqlgen-sft-data` in `ansh251/main`.

- Training release under `sft/sft-prep-20261206-v1/qwen_teacher/qwen-coder7b-full-c200-plus-zero-v2/tokenized`.
- Frozen prompts and fixtures under `sft/evaluations/qwen-c200-zero-8m-val-576-v2`.
- [Zero generation](https://modal.com/apps/ansh251/main/ap-Jo1dpjUDCjUCzO7Ev5dkUK) · [Retry](https://modal.com/apps/ansh251/main/ap-bMWW7qjGpEsD2mePtaAskL) · [Publication](https://modal.com/apps/ansh251/main/ap-sp9WCmsj7RmA7B6Y7Clthq) · [Frozen-panel evaluation](https://modal.com/apps/ansh251/main/ap-1XK2Vu9lRpuxINUXQGjals)
