"""Run the saved real Shop SQL decision probes on any verified GAW-PO checkpoint."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import modal

from RL.baseline_goldilocks.common import digest,volume,write_json
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.preference_sql.localized.prefix_eval.gpu import continuations,decision_logprobs,evaluate_rows
from RL.preference_sql.mined.evaluate import load_sampler
from RL.preference_sql.settings import BASELINE,INITIAL
from .settings import ARTIFACTS,INI_SHA,OUTPUT

app=modal.App('sqlgen-gawpo-conditional-diagnostic')
DECK=Path('artifacts/rl/localized-dpo-1000/prefix-diagnostic/deck.json')


@app.function(image=runtime,gpu='A10',cpu=(2,4),memory=16384,timeout=650,
              startup_timeout=420,volumes={'/vol':volume},retries=0,single_use_containers=True)
def conditioned_inference(score, spec, name, checkpoint=None, identity=None):
    """Supply identical observed prefixes, then score local and execution outcomes."""
    volume.reload()
    raw=(BASELINE/'manifest.json').read_bytes()
    if sha256(raw).hexdigest()!=spec['manifest_sha256'] or digest(INITIAL)!=INI_SHA:
        raise ValueError('Expected the frozen real prefix diagnostic')
    panel=spec['rows']
    check=sha256(json.dumps(panel,separators=(',',':')).encode()).hexdigest()
    if check!=spec['prefix_sha256']:
        raise ValueError('Conditioned prefixes changed')
    frozen={(r['example'],r['budget']):r for r in json.loads(raw)['panel']}
    for row in panel:
        prompt=frozen[row['example'],row['budget']]
        if prompt['source']!='shop_sql' or prompt['ids']!=row['prompt_ids'] or prompt['seed']!=row['seed']:
            raise ValueError('Changed frozen Shop SQL prompt')
    path=Path(checkpoint) if checkpoint else INITIAL
    llm,model=load_sampler(path,identity)
    margins=decision_logprobs(model,panel)
    records=[]
    for offset in range(0,len(panel),24):
        block=panel[offset:offset+24]
        sampled=evaluate_rows(score,block,continuations(llm,block,8,1.0))
        greedy=evaluate_rows(score,block,continuations(llm,block,1,0.0))
        for i,(row,answers,one) in enumerate(zip(block,sampled,greedy,strict=True),offset):
            records.append(dict(example=row['example'],cohort=row['cohort'],budget=row['budget'],
                                answers=answers,greedy=one[0],decision_logprobs=margins[i]))
    path=OUTPUT/'conditioned'/f'{name}.json'
    write_json(path,dict(outputs=records,prefix_sha256=check))
    volume.commit()
    return str(path)


def compare(judge,name,checkpoint,identity):
    """Report the same real prefix decisions by cohort and measured family."""
    from tokenizers import Tokenizer
    from RL.preference_sql.localized.prefix_eval.report import evidence,id_of,decision_family

    spec=json.loads(DECK.read_text())
    remote=modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
    requests=[conditioned_inference.spawn(judge.score,spec,'step8'),
              conditioned_inference.spawn(judge.score,spec,name,checkpoint,identity)]
    paths=[Path(c.get()).relative_to('/vol') for c in requests]
    with ThreadPoolExecutor(max_workers=2) as pool:
        raw=list(pool.map(lambda p:json.loads(b''.join(remote.read_file(str(p)))),paths))
    seq=list(map(id_of,spec['rows']))
    if any(list(map(id_of,r['outputs']))!=seq or r['prefix_sha256']!=spec['prefix_sha256'] for r in raw):
        raise ValueError('Conditioned samples disagree on prefix identity')
    tok=Tokenizer.from_file('/private/tmp/sqlgen-sft1-probe-tokenizer.json')
    entries={}
    families={}
    for i,row in enumerate(spec['rows']):
        family=('identifiers' if row['correct_atom'] and row['correct_atom'][0] in ('VAR','IDENTIFIER')
                and row['component']!='expressions' else 'expressions_aggregations'
                if row['component']=='expressions' else 'predicate_values'
                if row['correct_atom'] and row['correct_atom'][0] in ('STRING','NUMBER')
                else decision_family(row))
        families.setdefault((row['cohort'],family),[]).append(i)
        families.setdefault((row['cohort'],'all'),[]).append(i)
    for (cohort,group),indices in families.items():
        result={}
        for label,model in zip(('step8',name),raw,strict=True):
            attempts=[evidence(tok,spec['rows'][i],a) for i in indices for a in model['outputs'][i]['answers']]
            complete=[a for a in attempts if a['reward'] in (0,1)]
            result[label]=dict(next_decision=mean(a['correct_decision'] for a in attempts),
                               native=mean(a['reward'] for a in complete) if complete else None,
                               native_scored=len(complete),
                               parseable=mean(a['parseable'] is True for a in attempts))
        entries[f'{cohort}/{group}']=dict(questions=len(indices),scores=result)
    out=ARTIFACTS/'metrics'/f'conditioned-{name}.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(entries,indent=2)+'\n')
    return entries
