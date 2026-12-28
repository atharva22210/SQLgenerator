# SFT-3 pass@16 validation

## Question

How often does at least one of16 temperature-one SQL samples execute correctly on the219 eligible validation prompts?

## Prediction

Pass@16 cannot be lower than the cached pass@8 on the same samples. The size of the gain was unmeasured before this extension.

## Controlled settings

Selected SFT-3 checkpoint: segment8, SHA256 `34ecff713584a3018ce21fd07af478e5bd826abcb7764dbf385794bc8ebf0ab5`. Reuse the eight scored samples and generate eight more per prompt with a100,000 seed offset. Two A10 vLLM replicas; T1/top_p1/top_k-1;1536 response cap and4096 context guards. Unchanged native MySQL verifier. No training, data changes or checkpoint reselection.

## Measured results

- Cached pass@8: 17.35%.
- Pass@16 full219-prompt bounds: **21.46%–21.92%**.
- Known success groups: 47/219. Fully scored16-sample groups: 218/219.
- Unavailable individual rewards: 1; unresolved pass@16 groups: 1.

| Difficulty | Prompts | Pass@16 lower bound | Upper bound |
|---|---:|---:|---:|
| easy | 158 | 27.85% | 28.48% |
| medium | 61 | 4.92% | 4.92% |

## Explanation

At n=16, pass@16 is the fraction of prompt groups with at least one correct query. Missing verifier outcomes remain unknown. A group with a known success is determined even if another reward is unavailable; otherwise the report provides lower/upper bounds rather than fabricating a binary label.

## Limitations

One fixed prompt set and one sampling seed scheme; this does not establish generalization to new databases or GRPO readiness. The original evaluation/checkpoint selection remains frozen.

## Next experiment

Review these results before deciding whether additional training or RL is justified. No GRPO or weight update is launched.

## Artifacts

/vol/sft/easy_medium_curriculum/sft3-20261228-v1/evaluation-8/pass16

`manifest.json`, `metrics.json`, merged `rollouts.jsonl`; additional generation and native reward caches are in the adjacent `pass16-extra/` directory.
