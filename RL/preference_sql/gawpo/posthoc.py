"""Score fixed training trajectories and compare edited/shared token behavior."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import modal

from RL.baseline_goldilocks.common import volume,write_json
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.preference_sql.worker import load_initializer
from .settings import ARTIFACTS,OUTPUT

app=modal.App('sqlgen-gawpo-fixed-token-diagnostic')


def summaries(model, panel):
    """Average log probabilities on immutable token groups for each branch."""
    import torch
    from RL.preference_sql.loss import answer_token_scores
    from .train import score_inputs

    total=defaultdict(float)
    counts=defaultdict(int)
    def record(kind,token_values):
        total[kind]+=float(token_values.sum())
        counts[kind]+=len(token_values)
    with torch.inference_mode():
        for off in range(0,len(panel),4):
            rows=panel[off:off+4]
            values=answer_token_scores(model,score_inputs(rows))
            for i,row in enumerate(rows):
                chosen,rejected=values[i],values[i+len(rows)]
                record('chosen',chosen)
                record('rejected',rejected)
                record('chosen_eos',chosen[-1:])
                record('rejected_eos',rejected[-1:])
                for name,indices in row.get('token_roles',{}).items():
                    sql_positions=[pos for pos in indices if pos>=row['rejected_start'] and pos<len(rejected)-1]
                    if sql_positions:
                        record(f'rejected/{name}',rejected[sql_positions])
    return {name:dict(nats_per_token=s/counts[name],tokens=counts[name])
            for name,s in sorted(total.items())}


@app.function(image=runtime,gpu='A10',cpu=(2,4),memory=16384,timeout=620,
              startup_timeout=420,volumes={'/vol':volume},retries=0,single_use_containers=True)
def run():
    """Compare all saved policies on the first block's exact same 160 prompts."""
    import torch

    volume.reload()
    first=OUTPUT/'blocks/00/selection.json'
    dat=first.read_bytes()
    panel=json.loads(dat)['pairs']
    model=load_initializer()
    result={'step8':summaries(model,panel)}
    for folder in sorted((OUTPUT/'blocks').glob('[0-9][0-9]')):
        final=folder/'training.json'
        if not final.exists():
            continue
        train=json.loads(final.read_text())
        for path in train['checkpoints']:
            ck=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            if ck['identity']!=train['identity'] or ck['selection_sha256']!=train['selection_sha256']:
                raise ValueError('Fixed-token diagnostic received a mismatched checkpoint')
            model.load_state_dict(ck['model'])
            label=Path(path).stem
            result[label]=summaries(model,panel)
            print('GAW_FIXED_STATE',label,flush=True)
    destination=OUTPUT/'fixed-token-likelihoods.json'
    receipt=dict(panel_sha256=sha256(dat).hexdigest(),pairs=len(panel),states=result)
    write_json(destination,receipt)
    volume.commit()
    return receipt


@app.local_entrypoint()
def main():
    result=run.remote()
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    (ARTIFACTS/'fixed-token-likelihoods.json').write_text(json.dumps(result,indent=2)+'\n')
    print('GAW_FIXED_DONE',list(result['states']),flush=True)
