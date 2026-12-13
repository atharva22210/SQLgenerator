# Qwen SQL post-training experiments

The 8M-input-token mixture B checkpoint is the reference for subsequent SQL
experiments. On the frozen MySQL panel it matched 1,889 of 3,061 original
prompts (61.71%) and 343 of 576 zero-thinking prompts (59.55%). A and C used
the same model initializer, schedule and evaluation inputs.

| Experiment | Record |
|---|---|
| Qwen zero-thinking backfill and release verification | [Dataset takeaways](zero_data/takeaways.md) |
| Initial trace-only SQL and abstention run | [Training takeaways](full/takeaways.md) |
| Full validation evaluation and complexity check | [Execution takeaways](execution/takeaways.md) |
| Same-question comparison of low, medium and high prompts | [Paired takeaways](paired/takeaways.md) |
| Mixture B rerun with direct-answer SQL | [Zero-thinking takeaways](zero_8m/takeaways.md) |
| Mixtures A, B and C | [Mixture takeaways](abc/takeaways.md) |

## Reproduce the mixture comparison

Use the repository's locked Python 3.13 environment. The trainer runs on one
A10 per arm and saves JSONL history to Modal volume `sqlgen-sft-data`. The
evaluation uses the frozen prompt IDs and fixture records from
`sft/evaluations/qwen-c200-zero-8m-val-576-v2` on that volume. The frozen
panel has 3,061 original Qwen validation prompts plus 576 zero-thinking
prompts tied to existing fixtures. No gold queries or inserted values appear
in the prompts. Batched Transformers 4.55.4 uses KV caching with greedy
decoding and at most 1,536 new tokens. Judgment runs on isolated MySQL 8.4,
which compares row multiplicities and preserves order for top-level
`ORDER BY`.

Use a new run label for independent repeats. The launcher saves checkpoints in
`sft/runs/qwen-mixture-<arm>-zero-8m-<label>` and scores in the directory
with the same name under `sft/evaluations`.

```sh
uv run --locked modal run --detach --profile ansh251 --env main \
  -m pretraining_experiments.qwen_sft.run::run --run-label repeat-01 --arms AC
```

The data generator and publisher record the settings used for the zero-thinking
backfill. Existing published releases can be consumed directly through the
training launcher. For the next phase, test forgetting with the same held-out
questions before and after a switch to high-only SQL. The planned LIMA data
quantity runs were dropped.
