# Training our model on Qwen-written SQL answers

Qwen is the frozen answer generator. The model being fine-tuned is our own
48.6M pretrained Transformer. The optimizer search is a [separate earlier
experiment](../initial_sft/search_takeaways.md), not the run called "full" below.
For all phases and the later filtering experiments, use the [experiment guide](../README.md).

The 8M-input-token mixture B checkpoint is the reference for subsequent SQL
experiments. In its historical evaluation it matched 1,889 of 3,061 original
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
  -m SFT.sql_finetuning.qwen_sft.run::run --run-label repeat-01 --arms AC
```

The data generator and publisher record the zero-thinking release settings.
The [sequential forgetting experiment](../../sequential_behavioral_forgetting/takeaways.md)
and [mitigation comparison](../../catastrophic_forgetting_mitigation/results/20261213-mitigation-v2/Takeaways.md)
are completed follow-ups. The planned LIMA data-quantity runs were dropped.

Later filtering comparisons use a newer judge and matched vLLM decoding; they
regenerate/rescore the original B checkpoint as a control. Its matched-engine
original-prompt accuracy is 60.24%, not the 61.71% historical rate above. The
[filtering report](../token_share/takeaways.md) preserves all three evaluations
and explains which baseline belongs in each comparison.
