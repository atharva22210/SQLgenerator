# RL dataset preparation and source quality audit

## Question

Can the selected public sources supply a diverse, sufficiently reliable MySQL
dataset for the next RL phase while avoiding known historical task overlap?

## Prediction

Prior author validation should reduce obvious syntax problems, but source-specific
semantic errors and historical overlap can still limit usable examples.

## Controlled settings

Pinned source revisions, official training splits only, deterministic candidate
selection and schema-separated validation. At most100 semantic judgments per
source, with a different-family second judge for uncertain and sampled accepted
cases. The [README](README.md) records methods and limitations.

## Measured results

Source collection completed on Modal, including the NVIDIA SQL-only file and
latest BIRD MySQL evaluation. DataFramer access was enabled and downloaded.
Its official 500-row test split is preserved as external data. Ten initial local
static-validation tests passed before expanding audit coverage tests.

An initial validator rejected legitimate database-qualified SpiderMan schemas.
The adapter was corrected and a regression test added. Subsequent static checks
accepted 3,500 SpiderMan candidate rows before deduplication. That was an
implementation correction, not evidence that the source schemas were invalid.

Full execution checks, the source audit and final split counts are pending.
Author-provided validation and static parser success do not establish semantic
correctness. The durable pipeline writes its measured report to Modal.

## Explanation

Deduplication removes repeated verification tasks and reserves schema families
for validation. Small semantic samples estimate candidate quality without the
cost of rejudging every source record. Existing raw downloads stay unchanged.

## Limitations

Full historical SynSQL and StarCoder training records are not present in this
workspace. Pretraining-disjointness is unverified. LLM judgments and confidence
are fallible. Sampled-source errors can remain among unreviewed records. Source
quotas can change after validation and overlap removal.

## Next experiment

Complete the authorized source audit and inspect its error categories. Review
the outputs before deciding whether a source needs broader semantic validation.
No reward, rollout or RL training code is introduced in this phase.
