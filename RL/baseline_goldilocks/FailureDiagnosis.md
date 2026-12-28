# Why did baseline SQL parsing fail?

## Question and prediction

Was the 90.9% SQLGlot failure rate caused by inference/cache/tokenizer problems,
unrestricted temperature-1 sampling, or unfamiliar target-domain inputs?
Before this diagnostic these explanations were unresolved. A cache problem
should improve with caching disabled; a sampling-only explanation should
largely disappear with greedy decoding. An input-domain problem should persist
on new prompts while old prompts remain usable with the same checkpoint.

## Controlled settings

Use the unchanged original token-share SFT checkpoint and existing inference
export. Select four baseline RL prompts: one each easy/medium/hard training
example plus one validation example. Select four archived SFT prompts: two
zero-budget and two low-budget. This is a small diagnostic panel, not a random
accuracy estimate. It has no training or dataset writes.

Two independent A10 workers compare automatic prefix caching off/on. Keep
BF16, FlexAttention, paged KV caching, chunked prefill, response cap 1,536,
prompt IDs and seeds fixed. Generate one greedy answer, eight answers at the
previous temperature .8/top_p .95, and eight at temperature 1/top_p 1 per prompt.
The table measures SQL parseability, not execution correctness. Each cache
setting produced 136 responses, 272 responses total.

Native BF16/FP32 next-token predictions were checked along the first 64 tokens
of each uncached greedy trajectory using one causal teacher-forced forward,
avoiding 64 repeated full-prompt computations. This checks SQL content beyond
the original four-token header check. The initial CPU autoregressive approach
was stopped and replaced by this faster equivalent fixed-prefix check.

## Measured results

| Decoding | Old SFT prompts, cache off | New RL prompts, cache off | Old SFT prompts, cache on | New RL prompts, cache on |
|---|---:|---:|---:|---:|
| Greedy | 4/4 parseable | 0/4 | 4/4 | 0/4 |
| Temperature .8, top_p .95 | 32/32 | 0/32 | 32/32 | 1/32 |
| Temperature 1, top_p 1 | 30/32 | 2/32 | 30/32 | 1/32 |

- The unchanged tokenizer matches the expected vocabulary fingerprint:
  `05b8bb66ea18f8328e785424de06fd6653c9147a7dbe686a4dd1627e224e85a1`.
- Native BF16 greedy predictions match the first up-to-64 vLLM tokens on all
  eight cases; FP32 matches six of eight, consistent with precision-dependent
  argmax differences. This is not full-length probability-distribution parity.
- Cache-on/off full greedy outputs are identical for seven of eight prompts.
  The hard RL prompt differs, but both outputs are malformed. Repeated greedy
  calls also differ on some RL inputs; no exact global determinism is claimed.
- Old prompt example: one short unqualified CREATE TABLE for
  `restorative_justice`, followed by a per-year count question. Its greedy
  response is syntactically valid COUNT/GROUP BY SQL.
- New easy prompt example: three backtick-quoted, database-qualified election
  tables, primary/foreign keys and a simple maximum/minimum county-population
  question. The uncached greedy answer selects from the wrong table and emits
  the broken identifier sequence `election`.`party` without the opening
  backtick. This is malformed SQL, not a result-comparison error.
- Other new responses break quoted qualified names, invent tables/columns,
  mix database identifiers, or omit whitespace around JOIN. Lower temperature
  does not remove these failures on this panel.

## Explanation

The strongest supported explanation is an input-domain/schema-representation
generalization failure in the starting SFT model. Familiar archived prompts
still produce usable syntax with the same weights; unfamiliar RL schemas fail
even with greedy decoding, prefix caching disabled, and native prediction
agreement beyond the response header. The model can reproduce the response
tags while failing to ground SQL identifiers and syntax in these schemas.

The earlier 63.38% score is a different checkpoint (verified-answer CE after
the original SFT model), greedy decoding, and a different benchmark. The exact
original checkpoint used here scored 61.06% on that historical main panel.
Those scores cannot be read as an accuracy guarantee on SpiderMan schemas.

This diagnostic does not prove that quoting alone, table count alone or schema
length alone causes the gap: those properties covary with dataset/domain.
Cache and sampling differences are not supported as the primary explanation
for the observed collapse, but small numerical/cache effects are not ruled out.

## Limitations and next experiment

Eight selected prompts cannot explain every one of 3,454 parse errors or
estimate generalization accuracy reliably. Parsing is not execution correctness.
Native checks cover 64 tokens, not every full sampled trajectory. The two old
zero and two old low prompts also do not control every budget-dependent effect.

Next isolate schema presentation with paired prompts: same schema information
and question, but SFT-style unqualified CREATE formatting versus original
qualified formatting. Then examine multi-table versus single-table grounding.
Do not silently rewrite the frozen dataset or launch GRPO from near-all-zero
binary reward groups. Any schema adapter must be reversible and paired with
the verifier's database mapping. No formatting ablation or additional training
has been launched by this diagnostic.

## Evidence

Code: `diagnose.py`, `diagnose_gpu.py` in this experiment folder.
Local evidence: `results/diagnostic/{panel.json,audit.json,cache-0.json,cache-1.json,report.json}`.
Persistent evidence on `sqlgen-sft-data`:
`/rl_experiments/baseline-goldilocks-20261227-v1/diagnostics/cause-v1/`.
GPU run: https://modal.com/apps/rl-exp/main/ap-n0qGrauykvJCdToxNG3d0w
CPU report: https://modal.com/apps/rl-exp/main/ap-FLvptrZmXia9FXmIzc4BOJ
