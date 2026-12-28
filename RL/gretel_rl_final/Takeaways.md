# Final Gretel preparation: stopped before profiling

## Question and prediction
Can the existing shortlist supply a clean, fixture-sensitive curriculum with sufficient mixed-reward groups? A simpler source may help; student success was unmeasured.

## Controlled settings
Existing10,369-source shortlist, unchanged original SFT checkpoint, zero-thinking encoder, original queries and supplied INSERT fixtures. Strict source-ID, normalized/literal-template and lexical-near-duplicate checks; schema/database-disjoint splits. JEV six-aspect acceptance, native read-only MySQL sandbox, typed caches and executed targeted mutation gates. No weights or SpiderMan files changed.

## Measured results
Selection produced3,500 candidates and200 pilot records (170train/30validation). A scheduling error expired the first pilot before checks could run; its zero acceptance is not dataset evidence. Cached selection was reused with corrected deadlines.

Completed pilot:200 JEV judgments:39 accepted_proxy,62 flagged_incorrect_proxy,99 needs_review. Native verifier unavailable106;11 fixture setup failures;116 typed caches created, some unsupported for reward comparison.410 targeted mutants:283 changed results,114 equal,13 invalid. Gates overlap; do not add these counts as independent rejection totals.

All gates passed21 records:17train (9easy/7medium/1hard),4validation (2easy/1medium/1hard). All21 frozen records have typed reference caches, supplied fixture snapshots and tokenized zero-budget prompts. Only17 accepted training prompts remained, so the requested64-distinct-prompt profile was not launched. Parseability/pass@k/mixed-reward metrics are UNMEASURED, not zero. Expansion was not launched.

## Explanation and limitations
The pilot validation bottleneck precedes any evidence about student reward diversity. Contamination coverage is incomplete: the initial592 completed files and17,090 recovered files were checked;1,834 remain unresolved. No new matches were found during recovery. Full pretraining and some historical run records are unavailable. The21-record snapshot is provisional, NOT clean/GRPO-ready. Freeze status is frozen_not_grpo_ready. Existing sandbox restrictions and acceptance thresholds were not relaxed.

## Costs, validation and next step
Zero profiling GPU usage.200 completed JEV judgments plus bounded CPU selection/native/overlap work; exact billed dollars and API token costs were not available, so no invoice estimate is claimed.20 focused tests passed. All experiment work is deadline-stopped; a watchdog terminates task apps before the hard limit. Resume only missing contamination checks and review the pilot's semantic/native failure categories before proposing another curriculum. Do not train from this snapshot.

## Artifacts
Modal volume sqlgen-sft-data: /rl_data/gretel-rl-20261228-v1/frozen/ contains train.jsonl, validation.jsonl, prompt binaries/indexes, difficulty bins, fixtures/, reference-cache/, manifest.json, verifier-capabilities.json and sampling-plan.json. Parent folder retains candidates, all JEV/native/mutation caches and overlap reports. Deployment sqlgen-gretel-rl-verifier is separate from SpiderMan; it reports readiness false. No sampling distribution is recommended for GRPO yet; stored weights are provisional only.
