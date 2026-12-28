# Gretel curriculum audit takeaways

## Question
Can existing unused Gretel train material provide short-schema, populated-fixture SQL curriculum candidates without new data collection or training?

## Prediction
Unmeasured hypothesis: excluding the whole original SFT preparation pool may still leave many simpler tasks. No numerical yield or native-pass prediction was recorded. Static compatibility is expected to overestimate native compatibility.

## Controlled settings
Existing rl-exp/main volume sqlgen-sft-data only, with mounted sqlgen-data and post-train-data also inventoried. CPU workers use two CPUs and 8 GiB for source/schema auditing, two CPUs and 4 GiB for the native smoke. No GPU, training, new source downloads, corpus mutation, or weight changes. Source audit capped at 420 seconds, subsequent schema pass capped at 240 seconds, native smoke capped at 20 cases. The first source audit was preempted after approximately 216 seconds; the cached retry completed its 420-second bound. Progress snapshots are retained in progress.json.

Raw train: /vol/sft/sft-prep-20261206-v1/sources/gretel/train.parquet (100,000 rows), SHA256 2bee9ac07cf5057d36b5ea30fb47d948697e882f42bd1cc661185396287c0180. Official test: adjacent test.parquet (5,851 rows). Revision 740ab236e64503fba51be1101df7a1be83bf455d, recorded in the existing source manifest. [Pinned upstream source](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql/tree/740ab236e64503fba51be1101df7a1be83bf455d).

Original pool: /vol/sft/sft-prep-20261206-v1/prepared/mysql-candidates.parquet (45,000 rows). Original domain split: 39,759 train, 4,538 validation, 703 excluded. All 45,000 are excluded here, including examples that were never drawn into a particular checkpoint. Teacher replacements and documented D2/sequence recipes reuse this source pool. Baseline exposure JSON reports 41,575 SQL presentations, which is not a unique-source count.

## Measured results

| Gate | Rows |
|---|---:|
| raw_train | 100,000 |
| absent_from_original_45000_sft_pool | 55,000 |
| absent_from_all_scanned_historical_source_ids | 55,000 |
| absent_from_all_scanned_exact_normalized_questions | 54,913 |
| absent_from_official_gretel_test_id_and_question | 53,194 |
| readonly_and_guarded_mysql_static | 32,180 |
| all_tables_have_supplied_literal_insert_tuples | 25,081 |
| short_schema_2tables_12columns_512tokens | 24,444 |
| scope_qualified_and_static_native_syntax_screen | 19,803 |

The first four exclusion counts cover all100,000 raw train rows. Static gates are bounded measurements: 8,803 remaining eligible rows hit the time cap before static screening. Thus 19,803 is a measured lower bound, not a completed candidate release.

Historical scan: 3,555 readable files and 2,215,441 records, with 45,000 matched raw-train source IDs and 48,745 normalized task questions. Two Parquet files lacked identity/text columns; no read errors or historical-scan time/byte skips. Full inventory: 20,531 files. Candidate survivors have zero matching historical IDs and exact normalized questions in this scanned scope; consequently zero matching question-plus-schema pairs in that scope.

Static survivor difficulty: 15,157 easy, 4,327 medium, 319 hard under the existing structural score. Schema tokens:median 25, p90 42, maximum 103. Tables:median 1, p90 2, maximum 2. Columns:median 4, p90 6, maximum 12. Supplied fixture tuples:median 3, p90 7, maximum 40. These are difficulty heuristics, not student accuracy.

Native smoke: 18/20 original references passed MySQL 8.4.13 with the original supplied CREATE/INSERT fixtures; 17 successful results were nonempty and one was empty. All 20 panel IDs were subsequently confirmed in the completed overlap-audited static survivors. Two failed:source 80872 failed fixture setup with 1064 at unquoted usage; source 85434 failed query execution with 1146 because teams was absent. No SQL or fixture was repaired. Native pass labels apply to 18 exact examples only; 2 are measured native failures and 19,783 static survivors have not been native-checked.

Native selection: first 20 SHA256(source_id)-ranked independently screened survivors in raw train indexes 67,804 through79,999. This avoids the entire known older ingestion range and makes the bounded panel reproducible; it is not an unbiased estimate over every historical or future candidate. Native statuses, exact context/query hashes, server mode, and identities are in native-smoke.json. This checks execution, not natural-language semantic correctness.

SFT schema comparison covered all 19,803 static survivors against all 45,000 original SFT schemas: 4,648 shared normalized DDL; 4,716 shared structural signatures (table/column names and MySQL types); 15,087 were structurally schema disjoint. Of these, 10,369 also came after the old ingestion offset. Complete comparison: True. 12 of the 18 exact native passes were structurally schema disjoint. Structural signatures ignore column order and constraints; the separate normalized-DDL comparison preserves them. No renamed-schema similarity claim is made.

## Explanation
There is ample static supply for a small easier curriculum. The smoke demonstrates actual native execution for 18 unchanged fixtures/queries. Reserved names and native table-name resolution caused failures that the case-normalizing static scope screen missed. Native validation remains necessary before a curriculum release. Familiar schemas with different questions are counted separately by the schema comparison rather than silently called schema novel.

## Limitations
The mounted historical and posttrain trees contain no files. The original rl_train_2000.parquet and validation ledger are unavailable: the existing provenance/mysql-execution-manifest.json records 2,000 earlier native-verified RL rows and a final raw train offset 67,804, but not their individual IDs. Post-offset candidates avoid that known ingestion; source IDs below that offset cannot be certified unused with respect to the missing old RL pool.

The volume has SFT source/split/teacher/tokenized artifacts and aggregate baseline exposure, but no /vol/sft/distillation per-run manifests or sequence checkpoint exposure records. Local D2/sequence code references the same SQL source pool, supporting coverage for those documented recipes; this does not substitute for unavailable run records. Full SynSQL/StarCoder pretraining sources/manifests are absent. Token-only binaries and weights were not decoded; paraphrases, renamed schemas, semantic duplicates and unmounted corpora remain uncovered. Global unused/novelty is not certified. All historical evaluations were conservatively excluded along with training. No semantic judging or curriculum training was run.

## Next experiment
After team review, freeze a small post-offset panel that also passes the desired schema-novelty rule, then run native checks on that bounded panel and review question/reference semantics. Keep the 18 measured native passes distinct from the much larger static supply. Any student or curriculum experiment should separately specify its baseline, one changed variable, accuracy metric, and GPU budget before launch.

## Evidence
Local artifacts:inventory.json,audit.json,schema-index.json,native-smoke.json,progress.json. Existing raw/provenance data remain unchanged. Source audit:[Modal run](https://modal.com/apps/rl-exp/main/ap-LTVhRGayAHGZmoGVGIT5gP). Native smoke:[Modal run](https://modal.com/apps/rl-exp/main/ap-1iQ4B3WZmDp0KkOoD6ShP9). Schema index:[Modal run](https://modal.com/apps/rl-exp/main/ap-nSqGM0Dapv0xaBVk0gdi8b).
