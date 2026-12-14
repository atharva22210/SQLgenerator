# Qwen SQL teacher

See [plan.md](plan.md) for the approved keep/drop policy, single-GPU settings,
MySQL output comparison, resumable files, commands, and threshold-selection step.

- `core.py`: answer-free teacher prompt, response extraction, original-group policy.
- `execution.py`: isolated MySQL server and actual result comparison.
- `pipeline.py`: immutable inputs, journals, analysis IDs and final student encoding.
- `launch.py`: one L4/vLLM generation job followed by CPU stages.
- `mysql_check.py`: bounded CPU-only real-server integration check.

Local tests: `.venv/bin/python -m unittest discover -s tests -p 'test_qwen_sql_teacher.py' -v`.
Production teacher generation is not started by importing or testing this code.

## Ready dataset and inference prompts

Final SQL bins use **1–55 / 56–79 / 80–512 reasoning tokens**. Their root is:

```text
/vol/sft/sft-prep-20261206-v1/qwen_teacher/qwen-coder7b-full-c200/tokenized/
```

All 42,720 exported examples passed full-row verification. See the finalized-bin
section in [takeaways.md](takeaways.md) for the six counts and source links.

Use `export.inference_messages` with this tokenized root so inference uses the
new caps, then encode with the existing `tokenize.prompt_ids`. Legacy dataset
formatters retain their original limits for the untouched legacy data.

```python
from pretraining_experiments.qwen_sql_teacher.export import inference_messages
from pretraining_experiments.sft_data_analysis.tokenize import prompt_ids

messages = inference_messages(tokenized_root, budget="medium",
                              schema=schema, question=question)
ids = prompt_ids(student_tokenizer, messages)
```

The CPU-only finalizer for a completed generation run is:

```sh
.venv/bin/modal run --detach --profile ansh251 --env main \
  -m pretraining_experiments.qwen_sql_teacher.finalize \
  --output-name qwen-coder7b-full-c200 \
  --low-max 55 --medium-max 79 --high-max 512
```

It verifies frozen source inputs and does not load Qwen or provision a GPU.
