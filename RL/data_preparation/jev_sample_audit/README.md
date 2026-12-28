# JEV sample audit

Run the frozen panel, 100 examples per source, using the stored secret:

```bash
modal run --detach --profile rl-exp --env main -m RL.data_preparation.jev_launch
python -m unittest tests.test_rl_jev_audit tests.test_rl_data_preparation
```

Implementation: `../jev_audit.py`; Modal entrypoint: `../jev_launch.py`.
Runtime: Python 3.13, standard-library HTTP client, CPU-only Modal worker.
The `typesafe-jev` secret supplies `TYPESAFE_API_KEY`; no credential belongs in code.

Persistent results are in the `rl-exp/main` volume `sqlgen-sft-data`, under
`/rl_data/rl-mysql-20261226-v1/audit/jev-v1/`. `results.jsonl` contains exact
question/schema/query evidence and raw probabilities; request-hash case files
support resuming. `summary.json` contains per-source counts and successful-call
token usage. This folder preserves a compact local summary and analysis.

The audit asks six separate Choice questions: overall, projection, joins,
filters, aggregation, ordering. Each permits correct, incorrect or insufficient
context. SQL/schema text is preserved; supplied INSERTs and bounded CSV excerpts
provide evidence. Excerpts explicitly record whether they are complete.

The model is pinned to `jev-1.16.0`. Four known-answer controls run before the
panel. Confidence/probability thresholds of .8 route cases for review; they are
not calibrated estimates of correctness. Contradictory aspect judgments cannot
receive automatic acceptance. No examples are deleted or relabeled.

One request exceeded the default provider token limit. It was retried with the
documented long-context header, retaining the same full input. The other 399
successful cached decisions were reused. No facts were cut to force completion.

Source documentation: [API](https://docs.typesafe.ai/api/system-one),
[models, context and pricing](https://docs.typesafe.ai/models).
The December 2026 introductory input price used in the estimate is $0.021/M;
this changes to the published standard rate after December 31. The provider
invoice and Modal billing remain authoritative.
