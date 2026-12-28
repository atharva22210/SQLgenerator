# Gretel curriculum feasibility audit

This audit reads existing `rl-exp/main` Modal volumes and creates local audit
artifacts only. It does not fetch new datasets, run training, allocate GPUs,
change corpora, or update weights. Its candidate IDs are an audit result, not
an approved RL training release.

`inventory.json` records measured paths, Parquet row counts/columns, and small
available manifests. `audit.json` records the conservative source-ID/question
filter funnel, scope-aware static MySQL screen, short-schema sizes, and samples.
`schema-overlap.json` separately measures reuse of the original SFT schemas.
`native-smoke.json` records the requested maximum-20 unchanged-reference check
on the existing isolated MySQL 8.4.13 executor. Its pass count applies only to
those exact source identities, fixtures and queries.
Historical IDs from evaluation are conservatively excluded alongside training
IDs. Excluding the entire original 45,000-row SFT pool prevents an example that
was merely not drawn into one checkpoint from being called unused.

The short-schema rule is at most two tables, twelve columns, and 512 schema
tokens under the unchanged student tokenizer. Every declared table must have
at least one supplied literal INSERT tuple. The original SQL must pass the
existing read-only context guard and RL scope/name validation unchanged.
Static acceptance does not prove native MySQL compatibility or semantic
correctness; native verification is reported separately.

Run from the repository root, with the existing Python environment and Modal
credentials already configured locally:

```sh
modal --profile rl-exp run --env main -m RL.gretel_curriculum_audit.launch
modal --profile rl-exp run --env main -m RL.gretel_curriculum_audit.launch --audit-sources
modal --profile rl-exp run --env main -m RL.gretel_curriculum_audit.launch --schema-overlap
modal --profile rl-exp run --env main -m RL.gretel_curriculum_audit.native_launch
```

The CPU source scan has a 420-second internal bound and explicitly reports
skipped files and unfinished candidate screening. The subsequent schema audit
has a 240-second bound. Empty/unmounted historical trees, token-only data,
oversized JSON, paraphrases and renamed schemas prevent a global novelty claim.

The optional `--schema-index` mode prepares only reusable hashes of the 45k SFT
schemas while the source audit runs. The native launch's `--provisional` mode
selects hash-ranked independently screened examples from raw train indexes
67,804–79,999; their identities must subsequently be confirmed against the
completed overlap audit. The earlier ingestion stopped at offset 67,804.
