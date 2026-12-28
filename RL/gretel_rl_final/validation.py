"""Deadline-bounded semantic and supplied-fixture gates for frozen Gretel SQL.

Nothing here generates data or changes SQL labels. Mutation tests ask whether
the *existing* fixture distinguishes a targeted SQL mistake; they are evidence
of sensitivity, never a proof of semantic equivalence on every database.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

import sqlglot
from sqlglot import exp

from RL.data_preparation import jev_audit

POLICY_VERSION = 'gretel_final_six_aspect_targeted_v2'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    """Atomically publish one completed check; workers own distinct hash paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + str(threading.get_ident()) + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def targeted_mutations(sql):
    """Return <=12 read-only AST mutations, each tied to an actual SQL clause.

    Predicate removal/negation, aggregate substitution, distinct and ordering
    mistakes depend on supplied rows. Constant answer offsets and unconditional
    empty-result wrappers are intentionally excluded: they do not test fixtures.
    """
    tree = sqlglot.parse_one(sql, read='mysql')
    output = []
    seen = {tree.sql(dialect='mysql')}

    def add(family, changed):
        text = changed.sql(dialect='mysql')
        if text not in seen and len(output) < 12:
            seen.add(text)
            output.append(dict(family=family, sql=text))

    # Every copy is independently mutated; combining several mistakes would
    # make a changed answer impossible to attribute to a particular operation.
    for clause in ('where', 'having', 'qualify'):
        for index, node in enumerate(tree.walk()):
            original = node.args.get(clause)
            if original is None:
                continue
            changed = tree.copy()
            list(changed.walk())[index].set(clause, None)
            add(clause + '_remove', changed)
            changed = tree.copy()
            copied = list(changed.walk())[index].args[clause]
            copied.set('this', exp.Not(this=exp.Paren(this=copied.this.copy())))
            add(clause + '_negate', changed)
    replacements = {exp.GT: exp.LT, exp.GTE: exp.LT, exp.LT: exp.GT,
                    exp.LTE: exp.GT, exp.EQ: exp.NEQ, exp.NEQ: exp.EQ}
    for index, node in enumerate(tree.walk()):
        if type(node) in replacements:
            changed = tree.copy()
            copied = list(changed.walk())[index]
            copied.replace(replacements[type(node)](this=copied.this.copy(), expression=copied.expression.copy()))
            add('predicate_operator', changed)
        elif isinstance(node, (exp.Sum, exp.Avg, exp.Min, exp.Max)):
            changed = tree.copy()
            copied = list(changed.walk())[index]
            alternate = exp.Avg if isinstance(node, exp.Sum) else exp.Sum
            copied.replace(alternate(this=copied.this.copy()))
            add('aggregate_function', changed)
        elif isinstance(node, exp.Select) and node.args.get('distinct'):
            changed = tree.copy()
            list(changed.walk())[index].set('distinct', None)
            add('distinct_remove', changed)
        elif isinstance(node, exp.Ordered):
            changed = tree.copy()
            copied = list(changed.walk())[index]
            copied.set('desc', not bool(copied.args.get('desc')))
            add('order_reverse', changed)
        elif isinstance(node, exp.Join) and node.args.get('on'):
            changed = tree.copy()
            copied = list(changed.walk())[index]
            copied.set('on', exp.Not(this=exp.Paren(this=copied.args['on'].copy())))
            add('join_predicate_negate', changed)
    return output


def strength_gate(reference, outcomes):
    """Require executed discriminating mutants, with a stronger weak-output gate.

    Normal references need >=1 changed targeted mutant. Empty/NULL-only answers
    need changed mutants in >=2 independent operation families. Invalid SQL and
    timeouts never count as discrimination. This minimum is an explicit heuristic.
    """
    rows = reference['rows']
    weak = not rows or all(cell[0] == 'null' for row in rows for cell in row)
    changed = [item for item in outcomes if item['status'] == 'changed']
    families = sorted({item['family'] for item in changed})
    def operation(family):
        if family.startswith(('where_', 'predicate_')):
            return 'filters'
        if family.startswith(('having_', 'aggregate_')):
            return 'aggregation'
        if family.startswith('join_'):
            return 'joins'
        if family.startswith('order_'):
            return 'ordering'
        return family.split('_')[0]
    operations = sorted({operation(family) for family in families})
    # Removing and negating one empty-producing WHERE are correlated checks;
    # together they do not establish strong evidence across two operations.
    accepted = len(operations) >= (2 if weak else 1)
    return dict(accepted=accepted, weak_reference=weak, changed_families=families,
                changed_operations=operations,
                applicable=len(outcomes), changed=len(changed),
                equal=sum(item['status'] == 'equal' for item in outcomes),
                invalid=sum(item['status'] == 'invalid' for item in outcomes),
                pending=sum(item['status'] == 'pending' for item in outcomes),
                outcomes=outcomes,
                rule='one_changed_operation_or_two_for_empty_null_only')


def _request_jev(payload, deadline_epoch):
    """Use the existing six-aspect API contract with a bounded remaining budget."""
    long_context = False
    for attempt in range(3):
        remaining = deadline_epoch - time.time()
        if remaining < 3:
            raise TimeoutError('deadline')
        request = urllib.request.Request('https://api.typesafe.ai/v1/systemone',
            data=json.dumps(payload).encode(),
            headers={'Authorization': 'Bearer ' + os.environ['TYPESAFE_API_KEY'],
                     'Content-Type': 'application/json',
                     **({'TypeSafe-Danger-Zone-Long-Context': 'true'} if long_context else {})})
        try:
            with urllib.request.urlopen(request, timeout=min(45, remaining - 1)) as response:
                result = json.load(response)
                result['_audit_long_context'] = long_context
                return jev_audit.validate(result)
        except urllib.error.HTTPError as exc:
            detail = exc.read(4096).decode(errors='replace')
            if exc.code == 400 and 'max_tokens_exceeded' in detail and not long_context:
                long_context = True
                continue
            if exc.code not in (429, 500, 502, 503, 504):
                raise RuntimeError('JEV HTTP status ' + str(exc.code)) from None
        except (urllib.error.URLError, TimeoutError):
            pass
        if deadline_epoch - time.time() > 2 ** attempt + 3:
            time.sleep(2 ** attempt)
    raise TimeoutError('JEV_not_completed')


def _judge(row, root, deadline_epoch, cache_roots):
    state = jev_audit.state_for(row, root)
    payload = dict(model=jev_audit.MODEL, state=state, questions=jev_audit.QUESTIONS)
    identity = digest(payload)
    own = root / 'gretel_final_validation/jev/cases' / (identity + '.json')
    for folder in [own.parent, *cache_roots]:
        path = folder / (identity + '.json')
        if not path.exists():
            continue
        cached = json.loads(path.read_text())
        # Existing audit files retain exact state and full six-aspect responses.
        # A bare label, wrong model or different request is never compatible.
        if (cached.get('request_sha256') == identity and cached.get('state') == state
                and 'response' in cached):
            response = jev_audit.validate(cached['response'])
            value = dict(cached, decision=jev_audit.decision(response), reused=True,
                         cache_source=str(path))
            write_json(own, value)
            return value
    response = _request_jev(payload, deadline_epoch)
    value = dict(example_id=row['example_id'], status='reviewed',
                 decision=jev_audit.decision(response), request_sha256=identity,
                 state=state, response=response, reused=False)
    write_json(own, value)
    return value


def validate_records(root, records, deadline_epoch, commit=None, phase='pilot', shard=None,
                     *, judge_input=None, reference_check=None, persist_fixture_inserts=True,
                     extra_judge_cache_roots=(), mutations_for=None, fixture_root=None):
    """Validate existing records and return ``{'accepted': [...], 'report': ...}``.

    ``root`` owns the immutable fixtures and durable output caches. ``records``
    are dictionaries with example_id, verifier_split, original SQL/schema and
    supplied fixture fields. ``deadline_epoch`` is an absolute UTC Unix time;
    commit publishes completed per-record files to the mounted Modal volume.
    Phase/shard select disjoint reports, while SQL/JEV caches remain reusable.
    Accepted rows preserve prompt_ids/operation flags and gain validation facts.
    judge_input can replace large inserts with a bounded data excerpt.
    reference_check(row, typed_result) checks upstream answer parity before
    running the same fixture-strength tests. Set persist_fixture_inserts to
    false when a separate immutable fixture store owns the insert bytes.
    fixture_root limits the trusted CSV fixture registry to one experiment directory.
    """
    from RL.verifier.service import Verifier, Limits
    from RL.verifier.policy import guard, equal
    root = Path(root)
    commit = commit or (lambda: None)
    records = [dict(row) for row in records]
    if len({(r['verifier_split'], r['example_id']) for r in records}) != len(records):
        raise ValueError('Duplicate validation registry key')
    if any(r['verifier_split'] not in ('train', 'validation') for r in records):
        raise ValueError('Unknown verifier split')
    label = str(phase) + ('' if shard is None else '-' + str(shard))
    if not label.replace('-', '').replace('_', '').isalnum():
        raise ValueError('Invalid phase/shard label')
    out = root / 'gretel_final_validation' / label
    out.mkdir(parents=True, exist_ok=True)
    # Only actual JEV case directories are considered; never scan unrelated
    # source rows or accept completion counts as typed result-cache evidence.
    cache_roots = sorted(set(root.parent.glob('*/audit/jev*/cases')))
    cache_roots += sorted(set(root.parent.glob('*/gretel_final_validation/jev/cases')))
    cache_roots += list(extra_judge_cache_roots)
    mutations_for = mutations_for or (lambda row: targeted_mutations(row['reference_sql']))
    started = time.time()
    judge_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix='gretel-jev')
    judge_input = judge_input or (lambda row: row)
    judges = {r['example_id']: judge_pool.submit(_judge, judge_input(r), root, deadline_epoch - 5, cache_roots)
              for r in records if time.time() < deadline_epoch - 10}
    verifier = None
    completed = []
    accepted = []

    class DeadlineVerifier(Verifier):
        def _prepare_reference(self, key):
            if time.time() >= deadline_epoch - 5:
                self.unavailable[key] = 'deadline_before_reference'
                return
            super()._prepare_reference(key)

    from RL.data_preparation.final_execution_launch import fixture_evidence

    def bounded_fixture_evidence(row, memo):
        if time.time() >= deadline_epoch - 5:
            raise ValueError('deadline_before_fixture')
        if fixture_root is not None:
            return fixture_evidence(row, memo, approved_root=fixture_root)
        return fixture_evidence(row, memo)

    try:
        # The shared verifier provisions scoped readers, enables super_read_only,
        # guards original SQL and hashes typed references including server/limits.
        verifier = DeadlineVerifier(records, root / 'references',
            Limits(workers=8, query_ms=1000, max_rows=20000, max_bytes=4*1024*1024),
            fixture_evidence_fn=bounded_fixture_evidence)
        commit()

        def native(row):
            key = (row['verifier_split'], row['example_id'])
            evidence = dict(example_id=row['example_id'], native_available=key in verifier.references)
            if key not in verifier.references:
                return dict(evidence, reason=verifier.unavailable.get(key, 'native_unavailable'))
            reference = verifier.references[key]
            if reference_check is not None and not reference_check(row, reference['result']):
                return dict(evidence, native_available=False, reason='upstream_reference_mismatch')
            identity = dict(policy=POLICY_VERSION, split=key[0], example_id=key[1],
                            fixture=verifier.records[key]['_fixture_version'],
                            sql=row['reference_sql'], mysql_version=verifier.mysql_version,
                            limits=vars(verifier.limits), reference=digest(reference['result']))
            mutants = mutations_for(row)
            if mutants != targeted_mutations(row['reference_sql']):
                identity['mutations'] = digest(mutants)
            path = root / 'gretel_final_validation/strength' / (digest(identity) + '.json')
            if path.exists():
                cached = json.loads(path.read_text())
                if cached.get('identity') == identity and not cached.get('pending'):
                    return dict(evidence, strength=cached, reused=True)
            outcomes = []
            for mutant in mutants:
                if time.time() >= deadline_epoch - 5:
                    outcomes.append(dict(mutant, status='pending'))
                    continue
                try:
                    guard(mutant['sql'], str(row.get('database_id') or ''))
                    result = verifier._retry_execute(verifier.records[key], mutant['sql'])
                    same = equal(reference['result'], result, reference['ordered'], reference.get('order_indices'))
                    outcomes.append(dict(mutant, status='equal' if same else 'changed',
                                         result_sha256=digest(result), result_rows=len(result['rows'])))
                except Exception as exc:
                    outcomes.append(dict(mutant, status='invalid', error_type=type(exc).__name__))
            strength = dict(strength_gate(reference['result'], outcomes), identity=identity,
                            reference_rows=len(reference['result']['rows']))
            write_json(path, strength)
            return dict(evidence, strength=strength, reused=False)

        with ThreadPoolExecutor(max_workers=8, thread_name_prefix='gretel-native') as native_pool:
            futures = {native_pool.submit(native, row): row for row in records}
            for future in as_completed(futures):
                row = futures[future]
                try:
                    evidence = future.result()
                except Exception as exc:
                    evidence = dict(native_available=False, reason='native_' + type(exc).__name__)
                judge = judges.get(row['example_id'])
                try:
                    semantic = judge.result(timeout=max(.01, deadline_epoch-time.time()-2)) if judge else {}
                except Exception as exc:
                    semantic = dict(status='pending', decision='needs_review', error_type=type(exc).__name__)
                # Every aspect must be decidable: accepted_proxy alone permits
                # insufficient_context on non-overall aspects in the old audit.
                all_decidable = bool(semantic.get('response')) and all(
                    a['choice'] == 'correct' for a in semantic['response']['answers'].values())
                ok = (semantic.get('decision') == 'accepted_proxy' and all_decidable
                      and evidence.get('native_available') and evidence.get('strength', {}).get('accepted')
                      and not evidence.get('strength', {}).get('pending'))
                value = dict(example_id=row['example_id'], verifier_split=row['verifier_split'],
                             accepted=bool(ok), semantic=semantic, native=evidence, policy=POLICY_VERSION)
                write_json(out / 'records' / (digest([row['verifier_split'], row['example_id']]) + '.json'), value)
                completed.append(value)
                if ok:
                    accepted.append(dict({k:v for k,v in row.items() if not k.startswith('_')
                                          and (persist_fixture_inserts or k != 'fixture_inserts')},
                                         final_validation=dict(policy=POLICY_VERSION,
                                             jev_request_sha256=semantic['request_sha256'],
                                             strength=evidence['strength'])))
                if len(completed) % 5 == 0:
                    commit()
    finally:
        judge_pool.shutdown(wait=True, cancel_futures=True)
        if verifier is not None:
            verifier.close()
        commit()
    accepted.sort(key=lambda row: row['example_id'])
    strengths = [r['native'].get('strength', {}) for r in completed]
    report = dict(policy=POLICY_VERSION, phase=phase, shard=shard, total=len(records),
                  completed=len(completed), accepted=len(accepted), seconds=time.time()-started,
                  decisions=dict(Counter(r['semantic'].get('decision', 'pending') for r in completed)),
                  native_unavailable=sum(not r['native'].get('native_available') for r in completed),
                  weak_or_nondiscriminating=sum(r['native'].get('native_available', False)
                      and not r['native'].get('strength', {}).get('accepted') for r in completed),
                  pending=sum(r['semantic'].get('status') == 'pending' for r in completed),
                  mutation_counts={name:sum(s.get(name, 0) for s in strengths)
                                   for name in ('applicable', 'changed', 'equal', 'invalid', 'pending')},
                  weak_reference_count=sum(s.get('weak_reference', False) for s in strengths),
                  typed_reference_cache=dict(verifier.stats) if verifier is not None else {},
                  native_smoke_reuse_note='Historical native completion labels are not repeated. Missing full typed outputs are populated once under shared compatible cache keys.',
                  deadline_epoch=deadline_epoch, ended_epoch=time.time(),
                  acceptance_note='JEV proxy plus populated original typed execution and targeted fixture sensitivity; no semantic proof.')
    write_json(out / 'report.json', report)
    (out / 'accepted.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in accepted))
    commit()
    return dict(accepted=accepted, report=report)
