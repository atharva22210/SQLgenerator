"""Prepare family-separated SQL practice and freeze its overlap audit."""
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sqlite3

from RL.balanced_opd.build import lexical_overlaps
from RL.balanced_opd.dataset import Encoder, jsonl, prompt_ids, user_messages
from RL.external_source_profile.final_business.export import templates
from RL.full_cycle.plan import cycle_plan
from RL.gretel_rl_final.selection import normalize, shingles
from RL.preference_sql.build import audit_pairs, official_rows, shape
from RL.verifier.policy import guard, requires_result_order
from .cases import build_families
from .settings import BUDGETS, LOCAL, SEED

TMP = Path('/private/tmp/sqlgen-final-business')
OLD = Path('/private/tmp/sqlgen-mined-preference')


def result_identity(values, ordered):
    """Keep question-required ordering and normalize optional row order."""
    normalized = [tuple(round(v, 5) if isinstance(v, float) else v for v in row) for row in values]
    return tuple(normalized) if ordered else Counter(normalized)


def check_families(rows):
    """Check Python oracles and every neighboring reference on both fixtures."""
    pools = defaultdict(list)
    for row in rows:
        pools[row['fixture'], row.get('example_alt',False)].append(row)
    witnesses = 0
    for relatives in pools.values():
        root = relatives[0]
        with closing(sqlite3.connect(':memory:')) as db:
            db.executescript(root['mysql_schema'])
            db.executescript(';'.join(root['fixture_inserts']))
            results = {}
            for member in relatives:
                if member['mysql_schema'] != root['mysql_schema'] or member['fixture_inserts'] != root['fixture_inserts']:
                    raise ValueError('A family must use an identical fixture and visible schema')
                query = guard(member['reference_sql'])
                ordered = requires_result_order(query,member['question'])
                actual = db.execute(member['reference_sql']).fetchall()
                if result_identity(actual,ordered) != result_identity(member['expected'],ordered):
                    raise ValueError(f"Oracle mismatch: {member['example_id']}")
                results[member['example_id']] = actual
            for member in relatives:
                ordered = requires_result_order(guard(member['reference_sql']),member['question'])
                chosen = result_identity(results[member['example_id']],ordered)
                for other in relatives:
                    if other is member:
                        continue
                    if chosen == result_identity(results[other['example_id']],ordered):
                        raise ValueError(f"No contrast witness: {member['example_id']} vs {other['example_id']}")
                    witnesses += 1
    return witnesses


def old_candidates(path, bucket, protected_ids):
    """Reuse unused validated candidate questions, never past training selections."""
    data = json.loads(path.read_text())
    twins = {r['example_id']:r for r in data['alternates']}
    variants = {r['example']:r['budget'] for r in data['prompts']}
    for p in data['rows']:
        if p['split'] != 'train' or p['example_id'] in protected_ids:
            continue
        twin = twins[p['example_id']+':alt']
        info = dict(bucket=bucket, family_id=p['domain'], preferred_budget=variants[p['example_id']])
        yield dict(p, **info), dict(twin, **info)


def filter_conflicts(pairs, protected):
    """Discard an entire contrast family if one member approaches protected data."""
    sentences = {normalize(r['question']) for r in protected}
    text_and_sql = [templates(r) for r in protected]
    questions, queries = map(set,zip(*text_and_sql))
    by_shape = defaultdict(list)
    for row,(question,_) in zip(protected,text_and_sql,strict=True):
        by_shape[shape(row['reference_sql'])].append(shingles(question))
    clashes = lexical_overlaps([p for p,_ in pairs],protected)
    rejected = set()
    kept = []
    for row,twin in pairs:
        q,sql = templates(row)
        grams = shingles(q)
        near = any(len(grams & t) >= 4 and len(grams & t)/len(grams | t) >= .60
                   for t in by_shape[shape(row['reference_sql'])])
        if (row['example_id'] in clashes or normalize(row['question']) in sentences or
                q in questions or sql in queries or near):
            if row['bucket'] == 'contrast':
                rejected.add(row['family_id'])
        else:
            kept.append((row,twin))
    return [(r,t) for r,t in kept if r['family_id'] not in rejected],len(rejected)


def main():
    frozen = TMP/'results/frozen'
    train, held = [jsonl(frozen/f'{split}.jsonl') for split in ('train','validation')]
    encoder = Encoder('/private/tmp/sqlgen-sft1-probe-tokenizer.json')
    prior = json.loads((OLD/'training-pool.json').read_text())['rows']
    older_raw = Path('artifacts/rl/sql-preference-pilot/experiment.json')
    if older_raw.exists():
        prior.extend(json.loads(older_raw.read_text())['rows'])
    prior_ids = {r['example_id'] for r in prior}
    official = list(official_rows([TMP/'shop-official-validation.jsonl',TMP/'shop-official-test.jsonl']))
    original = list(build_families())
    witness_count = check_families([r for pair in original for r in pair])
    candidates = original + list(old_candidates(OLD/'candidates.json','repair',prior_ids))
    candidates += list(old_candidates(OLD/'anchors.json','replay',prior_ids))
    candidates,rejected = filter_conflicts(candidates,train+held+official)
    rng = Random(SEED)
    groups = defaultdict(list)
    for row,twin in candidates:
        groups[row['bucket'],row['style'],row['split']].append((row,twin))

    selected = []
    for (bucket,style,split), entries in groups.items():
        if bucket == 'contrast':
            # Keep entire held-out families together. Give each question one
            # budget, then rotate budgets across family members.
            families = defaultdict(list)
            for pair in entries:
                families[pair[0]['family_id']].append(pair)
            for i,(family,pairs) in enumerate(sorted(families.items())):
                for j,(row,twin) in enumerate(pairs):
                    selected.append((row,twin,BUDGETS[(i+j)%4]))
        else:
            rng.shuffle(entries)
            for i,(row,twin) in enumerate(entries):
                selected.append((row,twin,BUDGETS[i%4]))

    rows=[]; twins=[]; prompts=[]
    for row,twin,budget in selected:
        row['schema_fingerprint']=sha256(normalize(row['mysql_schema']).encode()).hexdigest()
        variants={b:dict(prompt_ids=prompt_ids(encoder,user_messages(row,b))) for b in BUDGETS}
        row.update(prompt_variants=variants,prompt_ids=variants[budget]['prompt_ids'])
        rows.append(row)
        twins.append(twin)
        prompts.append(dict(example=row['example_id'],budget=budget,source=row['style'],seed=SEED+len(rows),
                            ids=variants[budget]['prompt_ids'],split='train'))
    coverage=audit_pairs(rows,train+held,encoder)
    development=[r for r in rows if r['split']=='development']
    training=[r for r in rows if r['split']=='train']
    if {r['database_id'] for r in development} & {r['database_id'] for r in training}:
        raise ValueError('A development database leaked into training')
    rng.shuffle(prompts)
    audit=dict(frozen=coverage,official_questions=len(official),excluded_previous_training_ids=len(prior_ids),
               rejected_contrast_families=rejected, sqlite_directional_witnesses_before_filtering=witness_count,
               populations={'/'.join(key):n for key,n in Counter((r['split'],r['style'],r['bucket']) for r in rows).items()})
    bundle=dict(rows=rows,alternates=twins,prompts=prompts,audit=audit,rl_digest=cycle_plan(train,held)['digest'],
                validation_sha=sha256(Path('/private/tmp/sqlgen-opd-val1000.json').read_bytes()).hexdigest())
    output=Path(LOCAL)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(bundle,sort_keys=True)+'\n')
    print('CANDIDATES',json.dumps(audit),flush=True)


if __name__=='__main__':
    main()
