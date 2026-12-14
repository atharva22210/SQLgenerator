# SQL fine-tuning experiments

| Folder | What it covers |
|---|---|
| [Mixture comparison](mixture_comparison/takeaways.md) | A/B/C recipes, validation accuracy, zero-thinking evaluation, and training curves |
| [Data preparation](data_preparation/takeaways.md) | Qwen rewrites, zero-thinking targets, and the frozen evaluation panel |
| [Hyperparameter search](hyperparameter_search/takeaways.md) | The 13 optimizer candidates, the selected recipe, and the 8M versus 16M check |

The reference checkpoint is **mixture B at 8M input tokens**. Its MySQL
execution accuracy was **61.71%** on 3,061 original prompts and **59.55%**
on 576 zero-thinking prompts. Each report includes measured results and
source links. The figures and CSVs can be read directly from this repository.

## Reproduce the mixture comparison

Use the repository's locked Python 3.13 environment. Training saves JSONL and
checkpoints under `sft/runs/qwen-mixture-<arm>-zero-8m-<label>` on
`sqlgen-sft-data`. Evaluation reads the frozen panel at
`sft/evaluations/qwen-c200-zero-8m-val-576-v2` and writes scores to the
corresponding run name under `sft/evaluations`.

```sh
uv run --locked modal run --detach --profile ansh251 --env main \
  -m SFT.sql_finetuning.qwen_sft.run::run --run-label repeat-01 --arms AC
```

Use a new run label for independent repeats.

## Reproduce the pretrained evaluation

Use the same Modal profile to evaluate the initializer on the frozen panel.
The launcher checks native-token parity before using vLLM. Cached
Transformers is the fallback and is also the decoder used for A, B, and C.

```sh
uv run --locked modal run --detach --profile ansh251 --env main \
  -m SFT.sql_finetuning.qwen_sft.run::pretrained
```

To regenerate the static report figures from the checked-in CSV files, run
`uv run --no-project --with matplotlib==3.11.2 python SFT/sql_finetuning/qwen_sft/plot_results.py`.
