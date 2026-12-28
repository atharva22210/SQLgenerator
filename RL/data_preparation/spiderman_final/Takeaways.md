# Final SpiderMan RL dataset

## Question
Can we freeze a usable, verified SpiderMan-only pool without relaxing checks to reach a numerical target?

## Prediction
A clean subset should reach roughly 2,000 unique training questions after semantic and native execution checks. This was a prediction, not a guarantee.

## Controlled settings
Official 4,663 training records considered; 682 official test examples remain external. Static checks/deduplication retain 2,862 candidates. Existing static, native and 100-example semantic caches reused. New JEV first pass uses a single overall question; uncertain and deterministic 10% quality-control cases receive six-aspect review. Same .8 confidence/probability routing gates; probabilities remain uncalibrated. Original question, SQL and custom 32K BPE unchanged. No generated reasoning; default zero-budget prompts end at the assistant header.

## Measured results
- 2,402 semantic acceptances; 460 semantic quarantine cases. Protocols: 2,012 overall, 750 overall-then-detailed, 100 original six-aspect cached.
- Native MySQL: 2,705 passed with populated referenced tables; 157 fixture setup failures. All candidate IDs covered.
- Intersection: **2,273** accepted/native-ready cases. **2,020 train**, **253 validation**, all SpiderMan, all execution-ready. Judge-only train/validation files are explicitly empty.
- Final quarantine: 589 (460 semantic; 129 additional native failures among semantic acceptances). Never relabel fixture-loading failures as incorrect SQL.
- Training complexity heuristic: 1,632 easy, 386 medium, 2 hard. Validation: 186 easy, 67 medium. This is a structural proxy, not an independently rated difficulty balance. Hard cases were not discarded merely for difficulty.
- Train prompt tokens median410/p90 1241/max3694; reference SQL median25/p90 81/max178.
- New Spider semantic API usage 12,842,589 tokens, estimated **$0.269694** at December introductory pricing. Prior 400-case audit $0.055420 and MertML discovery $0.001255 are separate; aggregate successful-call estimate $0.326369. CPU cost is separate, not retrieved from billing.
- Three real-fixture reward smoke checks accepted reference/self results and rejected deliberately empty same-column variants; this is a small plumbing test, not exhaustive reward validation.
- 32 exporter/semantic/preparation tests and 21 execution/preparation tests passed (overlapping suites). Independent post-export checks confirm no ID, database or exact-schema overlap between train/validation; all exported rows have explicit semantic acceptance and populated native passes.

## Explanation
Deduplication removes repeated verification tasks rather than lowering quality thresholds. JEV flagged ambiguities or weak confidence; populated MySQL checks remove fixture-dependent failures. A PyMySQL percent-sign identifier bug was fixed in CSV insertion templates while preserving actual identifiers and original reference SQL bytes. Native shards had completed, but aggregation stopped; completed shard results were recovered instead of rerunning their queries. The first premature export is preserved as incomplete history; use only frozen-verified.

## Limitations
The 15-minute compressed target was missed. Verification/export completed after the cutoff; current elapsed time from the compressed start is 31.6 minutes. No dataset expansion was performed after cutoff. JEV accuracy/calibration is not independently established. Four accepted train/validation examples were spot-checked against their question/query; this limited review is not a comprehensive semantic audit. Original Gretel contamination checks reused, 313 available supplemental files scanned with no exact specific-question hits; one historical directory unavailable. Full SynSQL/StarCoder pretraining records, paraphrases and transformed schemas are not covered. Execution on supplied fixtures does not prove equivalence on every possible database. Judge-only rewards are not validated. NVIDIA expansion deferred; LogicCat excluded; DataFramer official test preserved. MertML excluded for native schema incompatibility, overlap and unresolved licensing.

## Next experiment
Review this frozen pool and then choose the RL recipe separately. Do not start policy training from this preparation job. Prefer execution rewards on the populated fixtures; retain source/input hashes and validation isolation.

## Artifacts
Modal workspace rl-exp, environment main, volume sqlgen-sft-data. Final root:
`/rl_data/rl-mysql-20261226-v1/finalization-20261226-v1/spiderman-15min-v1/frozen-verified/`

Use execution_ready/train.jsonl and execution_ready/validation.jsonl. Official test is external_eval/spiderman.jsonl. report.json contains distributions and filtering; completion.json contains artifact SHA-256 receipts. LATEST_FINAL.json in the parent finalization directory points here. No model weights changed and no RL training started.
