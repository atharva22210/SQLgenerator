"""Create the candidate release and screen it against the frozen RL data."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sqlite3

from RL.balanced_opd.dataset import Encoder,audit,jsonl,prompt_ids,user_messages
from RL.preference_sql.build import audit_pairs
from RL.full_cycle.plan import cycle_plan
from RL.gretel_rl_final.selection import normalize
from .cases import build_cases
from .settings import BUDGETS,SEED


def check_fixture(row):
    with sqlite3.connect(':memory:') as db:
        db.executescript(row['mysql_schema'])
        db.executescript(';'.join(row['fixture_inserts']))
        actual=db.execute(row['reference_sql']).fetchall()
    if not actual or not all(v for v in actual) or Counter(actual)!=Counter(row['expected']):
        raise ValueError(f"Oracle mismatch for {row['example_id']}: {actual[:3]} vs {row['expected'][:3]}")


def main():
    # The earlier candidate and SFT tokenizer paths are local archival inputs.
    root=Path('/private/tmp/sqlgen-final-business/results/frozen')
    out=Path('/private/tmp/sqlgen-mined-preference')
    encoder=Encoder('/private/tmp/sqlgen-sft1-probe-tokenizer.json')
    train,held=[jsonl(root/(split+'.jsonl')) for split in ('train','validation')]
    plan=cycle_plan(train,held)
    prior=json.loads(Path('artifacts/rl/sql-preference-pilot/experiment.json').read_text())['rows']
    blocked=train+held+prior
    rows=[]; alternates=[]; prompts=[]
    for row,twin,budget_index in build_cases():
        for r in (row,twin):
            check_fixture(r)
        row['schema_fingerprint']=sha256(normalize(row['mysql_schema']).encode()).hexdigest()
        variants={b:dict(prompt_ids=prompt_ids(encoder,user_messages(row,b))) for b in BUDGETS}
        row['prompt_variants']=variants
        row['prompt_ids']=variants['zero']['prompt_ids']
        rows.append(row); alternates.append(twin)
        budget=BUDGETS[budget_index]
        prompts.append(dict(example=row['example_id'],budget=budget,source=row['style'],seed=SEED+len(prompts),
                            ids=variants[budget]['prompt_ids'],split='train'))
    coverage=audit_pairs(rows,blocked,encoder)
    split={p:{r['domain'] for r in rows if r['split']==p} for p in ('train','development')}
    if split['train']&split['development']:
        raise ValueError('A development domain entered training')
    staged_train=[r for r in rows if r['split']=='train']
    staged_dev=[r for r in rows if r['split']=='development']
    audit(staged_train,staged_dev,encoder)
    order=Random(SEED)
    order.shuffle(prompts)
    bundle=dict(rows=rows,alternates=alternates,prompts=prompts,coverage=coverage,rl_digest=plan['digest'],
                validation_sha=sha256(Path('/private/tmp/sqlgen-opd-val1000.json').read_bytes()).hexdigest())
    out.mkdir(exist_ok=True)
    (out/'candidates.json').write_text(json.dumps(bundle,sort_keys=True)+'\n')
    print('CANDIDATES',Counter((r['split'],r['style']) for r in rows),coverage)


if __name__=='__main__':
    main()
