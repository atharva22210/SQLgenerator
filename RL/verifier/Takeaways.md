# RL-1 execution verifier

## Question

Can both future GRPO GPU processes share one read-only native MySQL service and
receive correct, bounded execution rewards in batched calls?

## Prediction

Unmeasured before implementation: loading distinct fixtures once and caching full
typed references should avoid per-rollout database setup. Four workers should
serve128 rollout submissions in under a few seconds when warm. Security must
remain effective when the parser is bypassed.

## Controlled settings

- Read-only input: finalized2,768train/253validation; existing bins and sampling
  manifests untouched. No JEV, generation, model updates or policy training.
- One MySQL8.4.13 process running as OS user `mysql`,260 distinct populated
  fixtures, separate database-scoped SELECT-only credentials. Private socket,
  no TCP, blocked external networking, secure-file operations/LOCAL INFILE off,
  global super_read_only after setup. Admin credentials stay in memory and are
  never used to execute rollout SQL.
- Four workers,4 allocated CPUs,8192MB RAM;1s query timer with trusted kill
  watchdog,20000 rows,4MiB typed result budget,3s connect timeout. Local generic
  default remains1000 rows; saved reference statistics justified the deployed
  20000-row setting. No result truncation is accepted as equality.
- Shared bounded256 pending queue;128 maximum per batch; two simultaneous Modal
  inputs. Warm idle lifetime20min; cold restart reloads fixtures and reuses caches.
- Comparisons preserve duplicate multiplicity, NULLs, column positions, exact
  numeric normalization and outer ordering. Returned-key ties compare as groups.

## Measured results

### Typed reference cache and capability coverage

| Split | Registered | Reward-supported | Explicitly unavailable |
|---|---:|---:|---:|
| Train | 2768 | 2265 | 503 |
| Validation | 253 | 219 | 34 |
| Total | 3021 | 2484 | 537 |

Preparation stored counts/hashes, not compatible full typed results. Initial
creation produced3016 typed cache entries. A subsequent cold deployment reused
all3016 and created0. Four unordered LIMIT references are rejected before
execution; one reference exceeds the1s budget and has no successful cache entry.
The other532 unavailable cases have typed outputs but unsupported ordering.

Reasons:504 hidden outer ordering keys,28 LIMIT/tie uniqueness not proven,
4 unordered LIMIT references and1 query timeout. They receive `reward=None` with
`execution_status=unavailable`, not incorrect-query zero rewards. This is a
verifier capability restriction, not evidence that those dataset labels are bad.
No fixture failed initialization. Maximum supported reference result15297rows,
565038typed bytes. Startup measured105.39s initially and142.82s after deployment
restart (fixture loading and parsing are still required with cached outputs).

### Warm128-submission benchmark

64 correct/reference or comment-equivalent,32 incorrect and32 malformed
submissions, sampled across78 real fixtures. All128 expected rewards and IDs
matched. Malformed queries are rejected before native execution; throughput is
therefore submitted rollouts/second, not128 successful native SELECTs.

- Batch wall time **0.52763s**; **242.59 submissions/s**.
- Per-query execution latency median **18.52ms**,p95 **26.78ms**,max **111.79ms**.
- Python+MySQL CPU delta **1.59 CPU-seconds**, about3.01 average cores during the
  batch on the4-core allocation.
- RSS after batch: Python596807680bytes,MySQL1054584832bytes; combined about
  **1.54GiB**. This is a post-batch snapshot, not combined peak memory. Python
  peak RSS596840448bytes; cgroup aggregate memory was unavailable.
- Native expensive-query termination approximately **1.02s**. The dedicated
  watchdog regression overrides the server timer only inside trusted test code
  and confirms the watchdog kills a5s SLEEP early; no sleeping query remains.

## Correctness and safety evidence

47 focused local tests pass across verifier and existing preparation/export
helpers. Native tests pass for equivalent SQL, wrong/invalid SQL, writes,
multiple statements, cross-database attempts, duplicate/NULL results, ordered
versus unordered comparisons, empty widths, row/byte bounds and actual timeout
termination. Six direct privilege-bypass attempts fail even without AST checking
or the read-only transaction wrapper. Two concurrent64-rollout callers return
correct ordered results on shared data. A cold test restart reuses all6 compatible
synthetic reference caches. Terminating the actual server causes unavailable/None
rather than a false zero reward. Private-stream cleanup avoids draining oversized
results or producing PyMySQL destructor errors after closing the socket.

## Explanation

Fixture reuse removes setup from the update path, while a persistent reference
cache removes repeated reference execution. Fresh per-query scoped connections
cost some latency but prevent session contamination and cross-fixture privilege
reuse. SQLGlot is only the first layer; server grants, read-only mode, OS user,
network/file restrictions and enforced time/resource bounds remain independent.

## Limitations and next step

**Full-pool RL is not unconditionally ready:**537 references need a reviewed
ordering/uniqueness policy or a different explicitly approved limit. The future
trainer must use the capability manifest and retry/defer unavailable results;
never replace None with0. This task did not remove examples or edit sampling
manifests. Exact numeric matching may conservatively reject floating-point
rearrangements; no arbitrary rounding tolerance is introduced. Finite populated
fixtures cannot prove universal SQL equivalence. The warm mixed benchmark does
not predict cold startup or every possible rollout workload.

Next: review unavailable-reference handling before GRPO implementation. No GRPO
code, GPU training or model-weight changes are included here.

Deployment: `sqlgen-rl1-mysql-verifier` in `rl-exp/main`.
Persistent evidence and caches: `/vol/rl_verifier/rl1-v1/` on `sqlgen-sft-data`.
Local measurements: `results/{coverage.json,benchmark-128.json,native-tests.json}`.
