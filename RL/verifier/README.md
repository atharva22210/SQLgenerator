# RL-1 shared MySQL verifier

This service implements execution rewards only. It does not implement GRPO,
modify model weights, alter finalized datasets, or call JEV.

## Call from both future GPU processes

```python
import modal

# Each GPU uses the same app, environment and default parameters. This resolves
# one shared CPU container, not one database/container for each rollout.
verifier = modal.Cls.from_name(
    "sqlgen-rl1-mysql-verifier", "MySQLVerifier", environment_name="main"
)()

# Each GPU can send its 8 prompts × 8 rollouts in one64-item batch.
results = verifier.verify_batch.remote([
    {"example_id": example_id, "rollout_id": rollout_id, "response": text}
    for example_id, rollout_id, text in rollouts
], split="train")

if any(r["execution_status"] == "unavailable" for r in results):
    # Retry/defer those rollouts. NEVER turn reward=None into a zero reward.
    raise RuntimeError("Verifier/reference unavailable; defer this update")
rewards = [r["reward"] for r in results]
```

Run client code with the `rl-exp` Modal profile. `availability.remote("train")`
and `coverage.remote()` expose supported examples and explicit reasons for
unsupported references. A successful call has reward1 or0. Infrastructure,
queue-full and reference-unavailable cases have `reward=None`. Results preserve
input order and example/rollout IDs, including failure cases.

## Deployment and resource configuration

```bash
modal deploy --profile rl-exp --env main -m RL.verifier.launch
modal run --profile rl-exp --env main -m RL.verifier.launch::test
python -m unittest tests.test_rl_verifier
```

The existing MySQL8.4.13 CPU image and locked Python3.13/PyMySQL/SQLGlot
environment are reused. No GPU or new dependency is required. Default resources
are4 CPU cores,8192MB RAM,4 query workers, at most one container, and two
concurrent batched method invocations. Configure deployment resources with
`RL_VERIFIER_CPU_CORES` (4–8) and `RL_VERIFIER_MEMORY_MB` (at least8192).

Class parameters configure `workers`, `query_ms`, `max_rows`, `max_bytes`,
`connect_seconds`, `max_queue`, and `max_batch`. Both callers must use identical
parameters to share an instance. The local `Limits` default row cap is1000;
the deployed dataset configuration uses20000 after inspecting preparation
statistics: some references return more than1000 rows, up to15297. Default
query time is1000ms, bytes4MiB, connect timeout3s, pending queue256 and
maximum batch128. Results exceeding limits are rejected, never truncated and
compared as though complete.

The server stays warm across rollout batches. After20 idle minutes Modal may
scale it down; the next container loads fixtures once and reuses compatible
typed reference caches. Cold-start latency is separate from warm batch latency.

## Boundaries and reuse

- `policy.py` reuses SFT response-tag conventions, SQLGlot MySQL parsing and
  typed result normalization. Exactly one read-only query is permitted. Writes,
  DDL, locks, executable comments/optimizer hints, file functions, variables,
  unauthorized database qualifiers, volatile and unknown functions are denied.
- `server.py` reuses preparation's parameterized CSV-insertion template and SQL
  mode. One instance loads each distinct supplied fixture once. MySQL runs as
  the `mysql` OS user, with TCP disabled, secure file operations disabled,
  LOCAL INFILE disabled, and external container networking blocked.
- Each database has its own generated SELECT-only account. Generated SQL uses
  only those accounts and read-only transactions. Admin setup/watchdog access is
  separate. Server `super_read_only` is enabled after initialization.
- `service.py` owns a bounded thread pool. Each query gets an independent scoped
  connection, avoiding session contamination; all connections share the same
  loaded databases. Server-side timeouts plus a trusted KILL watchdog terminate
  work. Streaming row/byte limits kill and close overflowing queries without
  draining unlimited results.
- Reference cache identity includes split, example ID, exact reference SQL,
  fixture byte hash, MySQL version, SQL mode, limits and comparator/policy
  versions. Cached JSON contains typed output and an integrity digest, not DB
  passwords. Preparation caches stored counts/hashes rather than compatible
  full typed outputs, so these full reference outputs needed initial creation.

## Ordering and unavailable references

Compare unordered results as multisets, including duplicate rows. A reference
may use an outer `ORDER BY` for presentation even when the question only asks
for counts by city. In that case, the same counts in a different row order
receive credit. Recognizable sorting or ranking requests and ordered queries
with `LIMIT` or `OFFSET` retain the reference order. Permutations within
equal returned ordering keys remain valid. Records without question text use
the reference's outer `ORDER BY` to determine order sensitivity.
NULL, column positions, binary/text distinctions, dates and exact numeric values
are retained. Integer1/Decimal1.00/float1.0 agree; arbitrary numeric tolerances
are not applied. Aliases are ignored; empty result sets retain column count.

Order-sensitive references with hidden outer ordering keys are unavailable
because returned values alone cannot identify tie groups. LIMIT with
unproven ordering uniqueness, unordered LIMIT, volatile expressions and
unordered GROUP_CONCAT also fail closed. These records are **not declared bad
dataset labels**; they receive unavailable status rather than a false zero
reward. Full-pool training needs a reviewed policy for those references; do not
silently discard them or change the finalized sampling files.

## Artifacts and tests

Dataset read-only input:
`/vol/rl_data/rl-mysql-20261226-v1/final-20261227-v1/`.
Verifier-only outputs on the same volume:
`/vol/rl_verifier/rl1-v1/{coverage.json,availability.json,references/,native-tests.json,benchmark-128.json}`.
Training and validation reference caches are separate directories.

Native tests cover equivalent SQL, incorrect/invalid/write/cross-database and
multi-statement SQL, privileges with AST/transaction wrappers bypassed, row and
byte overflow, an expensive SELECT, actual interrupted SLEEP, no lingering
server query, duplicates/NULL/ordering, two concurrent64-item callers, cache
reuse across restart, and real server failure producing unavailable/None.
`checks.benchmark` uses128 real records across mixed fixtures, with64 correct
or equivalent,32 incorrect and32 malformed queries, preserving rollout order.

Primary MySQL documentation:
[SELECT timeout rules](https://dev.mysql.com/doc/refman/8.4/en/server-system-variables.html),
[optimizer hints](https://dev.mysql.com/doc/refman/8.4/en/optimizer-hints.html),
[KILL semantics](https://dev.mysql.com/doc/refman/8.4/en/kill.html).
