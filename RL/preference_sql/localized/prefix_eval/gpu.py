"""Paired teacher-forced probabilities and sampled SQL after the same prefix."""

from hashlib import sha256
import json
from pathlib import Path

import modal

from RL.baseline_goldilocks.common import digest, volume, write_json
from RL.full_cycle.plan import CAPS
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.preference_sql.localized.scale.settings import OUTPUT as SCALED
from RL.preference_sql.mined.evaluate import load_sampler
from RL.preference_sql.settings import BASELINE, INITIAL
from .settings import MODELS, OUTPUT, SAMPLES

app = modal.App('sqlgen-shop-sql-prefix-intervention-gpu')


def decision_logprobs(model, panel):
    """Score the observed wrong atom and corrected atom with the identical stem."""
    import torch
    from RL.preference_sql.loss import answer_token_scores

    records = [dict(prompt_ids=r['prompt_ids']+r['prefix_ids'],
                    chosen_ids=r['chosen_decision'],chosen_start=0,
                    rejected_ids=r['rejected_decision'],rejected_start=0) for r in panel]
    paired = []
    with torch.inference_mode():
        for offset in range(0,len(records),4):
            rows = records[offset:offset+4]
            logp = answer_token_scores(model,rows)
            for i in range(len(rows)):
                yes,no = logp[i].float().tolist(),logp[len(rows)+i].float().tolist()
                paired.append(dict(correct=sum(yes),wrong=sum(no),
                                   correct_first=yes[0],wrong_first=no[0]))
    return paired


def continuations(llm, panel, samples, temperature):
    """Generate only the suffix, retaining the original total response cap."""
    from vllm import SamplingParams

    prompts = [dict(prompt_token_ids=r['prompt_ids']+r['prefix_ids']) for r in panel]
    params = [SamplingParams(n=samples,temperature=temperature,seed=r['seed'],
                              top_p=1.,top_k=-1,max_tokens=CAPS[r['budget']]-len(r['prefix_ids']),
                              stop_token_ids=[0],detokenize=False) for r in panel]
    outputs = llm.generate(prompts,params,use_tqdm=False)
    return [[list(x.token_ids) for x in sorted(out.outputs,key=lambda t:t.index)] for out in outputs]


def evaluate_rows(score, rows, suffixes):
    """Execute complete queries through the same frozen Shop SQL verifier."""
    requests = [(f'{i}/{j}',r['example'],r['budget'],r['prefix_ids']+suffix)
                for i,(r,rest) in enumerate(zip(rows,suffixes,strict=True))
                for j,suffix in enumerate(rest)]
    results = [[] for _ in rows]
    for offset in range(0,len(requests),32):
        verdicts,_ = score.remote(requests[offset:offset+32],'validation')
        for record in verdicts:
            i,j = (int(value) for value in record['key'].split('/'))
            if j!=len(results[i]):
                raise ValueError('Verifier changed continuation identity')
            results[i].append(dict(suffix_ids=suffixes[i][j],
                                   **{k:record[k] for k in ('reward','reason','parseable','truncated','formatted')}))
    if [len(x) for x in results]!=[len(x) for x in suffixes]:
        raise ValueError('Missing suffix verdicts')
    return results


@app.function(image=runtime,gpu='A10',cpu=(2,4),memory=16384,timeout=700,
              startup_timeout=420,volumes={'/vol':volume},retries=0,single_use_containers=True)
def evaluate(score, spec, name):
    """Use the exact checkpoint and identical prefix for every paired trial."""
    volume.reload()
    if name not in MODELS:
        raise ValueError('Unknown checkpoint')
    manifest = (BASELINE/'manifest.json').read_bytes()
    if sha256(manifest).hexdigest()!=spec['manifest_sha256']:
        raise ValueError('The frozen validation manifest changed')
    frozen = {(r['example'],r['budget']):r for r in json.loads(manifest)['panel']}
    for row in spec['rows']:
        p = frozen[row['example'],row['budget']]
        if p['source']!='shop_sql' or p['ids']!=row['prompt_ids'] or p['seed']!=row['seed']:
            raise ValueError('Conditioned prompt did not come from the held-out Shop panel')
        n = len(row['prefix_ids'])
        if any(x[:n]!=row['prefix_ids'] for x in (row['original_ids'],row['correct_ids'])):
            raise ValueError('The prefixed tokens must occur in both verified histories')
    training = json.loads((SCALED/'arms/local_dpo/training.json').read_text())
    identity = training['identity']
    if (digest(INITIAL)!=identity['initializer_sha256'] or
            digest(SCALED/'selection.json')!=identity['selection_sha256'] or training['steps']!=164):
        raise ValueError('Scaled model and initializer differ from the original experiment')
    path = INITIAL if name=='step8' else Path(training['checkpoints'][-1])
    if name=='scaled_final' and path.name!='step-164.pt':
        raise ValueError('Expected the original scaled final checkpoint')
    llm,model = load_sampler(path,None if name=='step8' else identity)
    panel = spec['rows']
    logprobs = decision_logprobs(model,panel)
    outputs = []
    for offset in range(0,len(panel),24):
        rows = panel[offset:offset+24]
        drawn = evaluate_rows(score,rows,continuations(llm,rows,SAMPLES,1.0))
        greedy = evaluate_rows(score,rows,continuations(llm,rows,1,0.0))
        for i,(row,eight,one) in enumerate(zip(rows,drawn,greedy,strict=True),offset):
            outputs.append(dict(example=row['example'],budget=row['budget'],cohort=row['cohort'],
                                decision_logprobs=logprobs[i],answers=eight,greedy=one[0]))
        print('SHOP_PREFIX_PROGRESS',name,len(outputs),len(panel),flush=True)
    evidence = dict(checkpoint=str(path),checkpoint_sha256=digest(path),
                    manifest_sha256=spec['manifest_sha256'],prefix_sha256=spec['prefix_sha256'],
                    outputs=outputs)
    write_json(OUTPUT/f'{name}.json',evidence)
    volume.commit()
    return dict(name=name,prompts=len(outputs),results=str(OUTPUT/f'{name}.json'))
