# Recovery on previously unsolved Shop SQL validation prompts

## Question and controls

Do either of the two saved mined-preference checkpoints solve Shop SQL cases that the original OPD step 8 or the last saved GRPO continuation failed on every trial? The checkpoints were previously evaluated only on a disjoint synthetic development set. This evaluation was explicitly requested as a targeted diagnostic after development, using fixed checkpoints.

- Use only Shop SQL questions from the frozen GRPO validation matrix. The OPD step-8 archive has 258 question–budget groups with eight known incorrect answers. The GRPO update-120 archive has 242. The intersection is 230. The union is 270 groups across 74 questions.
- Never put unavailable archived verdicts into a zero-reward cohort. Lock group identities before running either candidate. Use the original four budget prompts, original per-prompt seeds from the OPD validation manifest, temperature 1, and eight rollouts per group. The GRPO archive defines its cohort using its own saved rollout seeds.
- Evaluate the corrected mined RPO and matched chosen-only checkpoints, both at training update 15, on exactly the same union. Score with the read-only native MySQL verifier and the frozen typed reference caches. Preserve sampled output evidence for each candidate.
- Report both prior zero-hit cohorts separately. Distinguish a question solved in at least one budget from a question–budget group that gets a correct answer. For questions previously unsolved under all four budgets, count how many now have a correct answer under any budget. Also report repeated successes in at least two of eight trials. This difficulty-selected comparison measures recovery rather than overall held-out accuracy.

## Artifacts

[Modal inference run](https://modal.com/apps/rl-exp/main/ap-aUdRCFHeCShYvvQEsNZOP1)

The immutable local cohort manifest is in `artifacts/rl/sql-mined-preference/shop-recovery/panel.json`. The native rollout shards are stored under `sqlgen-sft-data:/sft/runs/sft1-step8-mined-preference-v1/targeted-v2/shop-recovery-v1/`.

## Measured recovery

Both checkpoints completed all 270 prompt groups. Four groups contained an unavailable verifier grade in at least one checkpoint. The comparison uses 266 common fully graded groups across the union. Each row below uses the fully graded intersection within that baseline subset. Baseline subsets overlap.

| Previously 0/8 on | Paired groups | RPO matched the fixture at least once | Chosen-only matched the fixture at least once | RPO semantically correct at least once | Chosen-only semantically correct at least once |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original OPD step 8 | 255 | 7 | 7 | 2 | 5 |
| GRPO update 120 | 238 | 7 | 11 | 5 | 10 |
| Both baselines | 227 | 1 | 3 | 0 | 3 |

A manual review checked every rollout credited by MySQL in the union against its question, reference and published schema. Zero, empty, or otherwise nondiscriminating results explain several nominal recoveries. The single RPO fixture match in the shared hard cohort counts distinct orders and uses a city predicate for the USA. It returns the same zero as the verified discount-code count and does not solve the question. The chosen-only arm generated correct answers to three shared hard prompts, each once in eight trials.

Examples from the chosen-only arm include identifying customers who never placed an order using a left join and a zero-order group count, counting returns by customer country using the three relevant tables, and counting reviews written in 2026 using `YEAR(review_date) = 2026`. For that last prompt a second answer matched the fixture while specifying only a lower date bound. The manual review counts one correct output.

Of the 50 fully graded distinct Shop questions that both baselines failed at every thinking budget, RPO recovered zero. Chosen-only recovered one, counting returns by country. Among the broader GRPO-only zero-hit cohort, both checkpoints produced repeated correct answers on three prompt groups. The broadest repeated recovery was counting customers grouped by country, on a prompt where the original OPD step-8 model had already produced a correct answer.

These are inference measurements on a fixed hard slice. The rest of the frozen validation and all Gretel prompts were untested in this diagnostic. No training ran. Exact counts and scored examples are saved in `metrics.json`, `semantic-review.json` and `recovery-examples.json` in the local Shop recovery folder.
