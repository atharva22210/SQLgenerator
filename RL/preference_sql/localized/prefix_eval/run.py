"""Preflight the adaptive prefixes and run the read-only intervention."""

from collections import Counter
from hashlib import sha256
import json

import modal

from RL.preference_sql.judge import ValidationJudge, app as judge_app
from .gpu import app as gpu_app, evaluate
from .settings import ARTIFACTS, LOCAL, MODELS

app = modal.App('sqlgen-shop-sql-prefix-intervention')
app.include(judge_app)
app.include(gpu_app)


def verify(score, options):
    """Lock one prefix per question/cohort with a good and a bad native completion."""
    queries = [(f'{i}/{side}',row['example'],row['budget'],row[field])
               for i,row in enumerate(options)
               for side,field in (('good','correct_ids'),('bad','original_ids'))]
    outcomes = {}
    for off in range(0,len(queries),32):
        results,_ = score.remote(queries[off:off+32],'validation')
        outcomes.update({r['key']:r for r in results})
    chosen = {}
    for i,row in enumerate(options):
        a,b = [outcomes[f'{i}/{side}'] for side in ('good','bad')]
        if a['reward']==1 and b['reward']==0 and b['reason']=='execution_result_mismatch':
            chosen.setdefault((row['cohort'],row['example']),row)
    return list(chosen.values())


@app.local_entrypoint()
def main():
    """Run both checkpoints using the same seeds and approved saved lists."""
    spec = json.loads(LOCAL.read_text())
    judge = ValidationJudge(scope='shop_sql')
    if judge.ready.remote()!=spec['manifest_sha256']:
        raise ValueError('Native verifier loaded a different held-out split')
    rows = verify(judge.score,spec.pop('options'))
    counts = Counter(row['cohort'] for row in rows)
    if not counts['unsolved'] or not counts['mixed']:
        raise ValueError('Both requested cohorts must have an eligible prefix')
    spec['rows'] = rows
    spec['prefix_sha256'] = sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    (ARTIFACTS/'deck.json').write_text(json.dumps(spec,indent=2)+'\n')
    calls = [evaluate.spawn(judge.score,spec,model) for model in MODELS]
    print('SHOP_PREFIX_PANEL',dict(counts),spec['audit'],flush=True)
    print('SHOP_PREFIX_CALLS',[call.object_id for call in calls],flush=True)
    print('SHOP_PREFIX_COMPLETE',json.dumps([call.get() for call in calls]),flush=True)
