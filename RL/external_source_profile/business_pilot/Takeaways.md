# Compact business SQL source pilot

## Question

Can execution-filtered unused Gretel or easy single-table Shop SQL supply a close match to the original SFT-1 prompt distribution and produce enough mixed rewards to justify expanding the source?

## Prediction

Unmeasured before the pilot. Gretel should be the closest distribution match because the original SFT data came from the same source. Shop SQL might benefit from especially consistent identifiers and populated fixtures. Neither source earns confidence in its references or student rewards from those properties alone.

## Controlled settings

- Match the measured SFT-1 training median of one table, four columns, and 71 prompt tokens. Rank by distance from these values and retain complete source rows. Keep the original SFT tokenizer, zero-thinking serializer, checkpoint, and native verifier.
- Use only publisher-confirmed execution-filtered Gretel examples in the existing 10,369-ID post-offset shortlist. Match the question, SQL, and fixture script against the release using exact text apart from trailing SQL terminators and outer whitespace. Publisher IDs are positional and differ from original Gretel IDs. [Execution-filtered release](https://huggingface.co/datasets/Emulated-Inc/text-to-sql-training-pool/tree/87fdf811af1e57d0532cb95705543c69c1272e0b)
- Use only easy single-table Shop SQL training questions. Copy each complete referenced table into an isolated fixture, verify the SQLite gold answer against the original database, and require the MySQL reference to return the same answer. Where questions use relative dates, preserve the publisher's 2026-10-01 date anchor. [Shop SQL release](https://huggingface.co/datasets/alexwengg/shop-sql-flint-distill/tree/d191279de83b5b43b26582699b7be303f6fa062b)
- Scan mounted historical SFT manifests and candidate text for overlap. Apply the existing six-aspect JEV policy, native read-only MySQL execution, and targeted fixture-strength gate. Cap the pilot screen at 144 candidates per source and sample 32–64 accepted prompts if available.
- Run one greedy completion and eight independent samples at temperature 1, top-p 1, zero thinking, and the existing 1,536-token completion cap. Count only fully scored groups in pass@k and mixed-reward denominators. Training and source expansion stay idle.

## Measured results

Of 10,369 shortlisted Gretel IDs, 10,363 appeared in the published raw snapshot. The exact join found 9,111 in the execution-filtered layer. A total of 6,462 passed the initial simple-query, single-table, populated-fixture checks, with 420 staged for overlap screening and shape matching. The Shop SQL training split had 1,058 records, including 410 publisher-labeled easy records. The scope check retained 202 simple single-table candidates. Seventy-eight use the publisher's calendar anchor.

The historical audit covered **1,300 files** and **21 manifests**, with **914,814** distinct question texts and zero unresolved paths. It excluded 10 Gretel candidates and zero Shop SQL candidates. The selected Gretel cohort covered 66 business domains.

| Screening measure | Execution-filtered Gretel | Shop SQL |
| --- | ---: | ---: |
| Screened | 144 | 144 |
| Median tables / columns / prompt tokens | 1 / 4 / 71 | 1 / 6 / 71 |
| Median schema tokens | 27 | 30 |
| Aggregate / WHERE / GROUP BY | 123 / 119 / 45 | 132 / 115 / 29 |
| JEV accepted proxy | 86 | 128 |
| Native reference available | 132 | 121 |
| Available references failing fixture strength | 16 | 4 |
| Passed all gates | 74 (51.39%) | 105 (72.92%) |
| Selected for profile | 64 | 64 |

The fixture-strength and JEV counts overlap. Shop SQL had nine SQLite/MySQL answer mismatches, ten unsupported ordered-limit references, and four MySQL syntax errors. Gretel had six native fixture setup errors and six unsupported ordering references. Both profiles use accepted rows only.

### Original SFT-1 evaluation

| Metric | Execution-filtered Gretel | Shop SQL |
| --- | ---: | ---: |
| Prompts with eight generated samples | 64 | 64 |
| Groups with all eight rewards available | 64 | 60 |
| Profiled median tables / columns / prompt tokens | 1 / 4 / 71 | 1 / 6 / 71 |
| Sampled SQL parseability | 93.16% | 73.44% |
| Greedy accuracy | 33/64 (51.56%) | 17/64 (26.56%) |
| Pass@1 | 37.50% | 17.50% |
| Pass@4 | 59.73% | 34.95% |
| Pass@8 | 65.63% | 40.00% |
| Mixed-reward groups | 36/64 (56.25%) | 23/60 (38.33%) |
| All-correct groups | 6 | 1 |
| All-incorrect groups | 22 | 36 |

Four Shop SQL groups had one unavailable reward each, all flagged by the verifier with native MySQL error 1525. Pass@k, mixed groups, and the all-correct/all-incorrect counts use the 60 complete groups. Greedy and parseability denominators include all 64 prompts and 512 samples respectively. Both inference calls passed the archived checkpoint parity check.

The pilot completed in about 13 minutes within the 25-minute limit. The offline suite ran 499 tests with one skip.

## Explanation

The prediction about distribution match held. The profiled Gretel panel exactly matched the target medians for table count, column count, and prompt length, and covered 43 business domains. Shop SQL matched prompt length with two additional median columns and a single domain. Shop SQL passed the validation gates more often. SFT-1 produced more correct and mixed groups on Gretel, so screening yield and model reward diversity favored different sources.

The compact Gretel shortlist offers substantially more reward diversity than the compact WikiSQL control, where 4 of 63 groups were mixed. The publisher filter is one part of this result. The pilot also restricted schema size, required intact supplied fixtures, excluded historical overlap, and applied fresh MySQL and JEV checks.

## Limitations

Gretel shares the SFT source distribution. Historical overlap is an audit of the mounted manifests and the configured lexical rules. Shop SQL candidates come from one synthetic e-commerce database and overlap in question templates. The compact selection is a compactness-ranked diagnostic sample.

## Next experiment

Prioritize unused execution-filtered Gretel for a separately approved follow-up. Replicate the measurements on a fresh source-ID and schema-disjoint batch, keeping the same gates and holding out entire schema families. Retain Shop SQL as an independent-domain diagnostic. Neither source was expanded or used for training during this pilot.

## Reproduction

Run the business-pilot source staging against the pinned public files and the saved Gretel schema-overlap shortlist. Stage the compact pool with the original SFT tokenizer. Launch `modal run --profile rl-exp --env main -m RL.external_source_profile.business_pilot.run --deadline DEADLINE_EPOCH`, using `SQLGEN_EXTERNAL_INPUT_DIR` for the staged bundle and historical replay modules. Evidence is under `sqlgen-sft-data:/rl_experiments/external-source-profile-20261229-v1/` in `business-pilot`, `unused_filtered_gretel`, and `shop_sql`. [Modal run](https://modal.com/apps/rl-exp/main/ap-DYX63n359jpDoVZ5qsPwXP)
