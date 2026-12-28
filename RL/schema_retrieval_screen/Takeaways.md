# Oracle/RAG screen and curriculum decision

## Question and prediction

Can schema reduction rescue the original SFT model on the same 50 RL examples?
If excessive context is the main cause, oracle-relevant tables should improve
execution; deployable question-only retrieval should retain much of that gain.
The predeclared exploratory recovery gate was at least 10/50 execution matches.
This threshold is a practical screen, not a statistical significance claim.

## Controlled settings

Same 50 IDs, original SFT checkpoint, unchanged questions, reference SQL and
populated fixtures. Same greedy BF16 vLLM settings, 1,536-token response cap,
two A10 replicas, standard paged KV caching, chunked prefill, prefix caching off.
All generated SQL was scored through the existing deployed MySQL verifier.
No unavailable rewards occurred. No weights, frozen dataset or split changed.

Reuse the existing schema catalogue extractor, BM25 retriever and RAG CREATE
renderer. All retained tables keep all their columns and declared PK/FKs.
The RAG renderer uses unqualified, quoted identifiers. This is a context sketch,
not an executed migration; original fixtures/reference queries remain unchanged.

Three arms: oracle tables selected using reference labels (diagnostic only),
BM25 top-two matching tables using only the question/schema, and full schema
using the same unqualified renderer. BM25 no-match requests fall back to full
schema; no answer-informed retrieval repairs or tuned synonyms are added.
Reference labels enter only oracle construction and post-selection recall
measurement. Prior original-format results are reused without regeneration.

## Measured results

| Prompt view | Parseable | Native result matches | Median prompt tokens |
|---|---:|---:|---:|
| Existing RL format, prior matched run | 7/50 (14%) | 0/50 | 583.5 |
| Full unqualified RAG rendering | 16/50 (32%) | 0/50 | 516.5 |
| Oracle tables, unqualified rendering | 32/50 (64%) | 4/50 (8%) | 175 |
| BM25-retrieved tables | 19/50 (38%) | 1/50 (2%) | 242 |

Truncations: oracle 5, RAG 9, full-unqualified 12. Oracle retains an average
1.58 tables. BM25 contains every required reference table on 39/50 tasks (78%),
with mean required-table coverage 86.67%. Nine tasks use no-match full-schema
fallback. Of the 39 fully covered retrieval cases, 38 still fail execution.

The sole RAG match is not semantically reassuring: the question requests
instructor names containing `dar`, but the generated SQL joins students and
filters on `barrier`. Fixture equality is coincidental, not logical equivalence.
One oracle match also selects instructor IDs with a different filter, and
another adds an unrequested Projects filter. The other two oracle matches
use the expected train-origin/member-country grouping logic. These manual
observations are not a full independent semantic re-audit.

## Explanation

Reducing schema context and removing database qualification improves syntax,
but does not restore reliable task execution. Even answer-informed table
selection produces few matches, some of them weak. Neither BM25 retrieval
alone nor unqualified rendering is a demonstrated remedy for this checkpoint.
This oracle is table-only, not perfect column selection or an SQL-plan oracle;
the results do not prove that every possible retriever would fail.

## Decision and next experiment

The retrieval gate failed, so no full-dataset retrieved-prompt release was
created and no RL/SFT training was launched. Preserve the current frozen data.
The parallel [Gretel feasibility audit](../gretel_curriculum_audit/Takeaways.md)
supports a small easier curriculum: 19,803 static candidates, 15,087 with
structurally disjoint schemas, and 10,369 additionally after the historical
ingestion boundary. Only 18 exact candidates currently have successful native
smoke evidence; 12 also have disjoint schemas. Static supply is not a verified
training release. Missing historical run manifests prevent global novelty claims.

Next, review a bounded Gretel shortlist for native compatibility, semantic
alignment and fixture discrimination, then profile the unchanged student for
mixed-reward groups. Student success on this shortlist is not measured yet.
Do not infer RL readiness from the 18 reference-query execution passes.

## Limitations and validation

One 50-example training panel, one checkpoint, greedy decoding and one untuned
BM25 recipe. Data-dependent oracle inputs cannot be deployed. Finite fixtures
can reward semantically wrong queries. A table reduction and unqualified
rendering occur together; the full-unqualified arm partially separates effects.
The adapter initially omitted the retriever's required schema-text field; this
was fixed and both focused tests passed before the resumed evaluation.
Fourteen focused verifier/profiling/retrieval tests passed afterward.

The investigation began at 20:24 UTC; the source/schema audit completed at
20:46:50 UTC. All evaluation and audit apps completed/stopped within the overall
30-minute investigation; no further GPU experiment was started afterward.
The intended 15-minute evaluation allocation was not enforced by a remote
wall-clock guard; no exact compliance with that sub-allocation is claimed.

## Artifacts

Local `results/`: report.json, panel.json, scored.json and three generation files.
Persistent on `sqlgen-sft-data`:
`/rl_experiments/oracle-rag-screen50-20261228-v1/`.
Source: schema.py, inference.py, run.py. Test: tests/test_schema_retrieval_screen.py.
Run: https://modal.com/apps/rl-exp/main/ap-ohIt5crx8czLzY6wPbrZ8j
