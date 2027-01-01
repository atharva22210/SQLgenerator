"""Read-only full-parameter projection benchmark and previous update audit."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean

import modal

from RL.baseline_goldilocks.common import digest, volume, write_json
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.preference_sql.settings import INITIAL
from RL.preference_sql.worker import load_initializer
from .settings import ARTIFACTS, INI_SHA, OUTPUT, PREVIOUS

app = modal.App('sqlgen-gawpo-full-parameter-profile')


@app.function(image=runtime,gpu='A10',cpu=(2,4),memory=16384,timeout=550,
              startup_timeout=420,volumes={'/vol':volume},retries=0,single_use_containers=True)
def profile(size):
    """Time exact JVPs on stratified archived rows before generating new data."""
    import torch
    from RL.preference_sql.loss import answer_token_scores
    from .weights import compute_weights

    volume.reload()
    selection = PREVIOUS/'selection.json'
    training = json.loads((PREVIOUS/'arms/local_dpo/training.json').read_text())
    if digest(INITIAL)!=INI_SHA or digest(selection)!=training['identity']['selection_sha256']:
        raise ValueError('Previous run or initializer changed')
    raw = json.loads(selection.read_text())['rows']
    groups = defaultdict(list)
    for r in raw:
        if r['bucket']!='replay':
            groups[r['style'],r['budget']].append(r)
    rng = Random(715123)
    panel = [row for group in groups.values() for row in rng.sample(group,min(size//len(groups),len(group)))]
    model = load_initializer()
    torch.cuda.reset_peak_memory_stats()
    profile_weights,elapsed = compute_weights(model,panel,verify=True)
    per_token = [v for row in profile_weights for v in row]
    parts = defaultdict(list)
    for row,weights in zip(panel,profile_weights,strict=True):
        lo,hi = row['decision_spans']['rejected']
        boundary = row['rejected_start']
        for i,w in enumerate(weights):
            category = ('reasoning_or_format' if i<boundary else 'previous_edit_window' if lo<=i-boundary<hi
                        else 'outside_previous_edit_window')
            parts[category].append(w)
    row_stats = {k:dict(tokens=len(v),mean=mean(v),min=min(v),max=max(v)) for k,v in parts.items()}
    peak = torch.cuda.max_memory_allocated()
    # Compare actual optimizer displacements and frozen-answer likelihoods.
    state0 = {name:value.detach().cpu().clone() for name,value in model.state_dict().items()
              if name in dict(model.named_parameters())}
    previous = state0
    checkpoints = {}
    for label,path in [('step8',None)]+[(Path(p).stem,p) for p in training['checkpoints']]:
        if path:
            state = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            if state['identity']!=training['identity']:
                raise ValueError('Historical checkpoint identity mismatch')
            model.load_state_dict(state['model'])
            named = state['model']
        else:
            named = state0
        d0 = sum(float((named[n].float()-v).square().sum()) for n,v in state0.items())**.5
        dp = sum(float((named[n].float()-v).square().sum()) for n,v in previous.items())**.5
        previous = {n:named[n].detach().cpu() for n in state0}
        with torch.inference_mode():
            observations = []
            for off in range(0,len(panel),4):
                chunk = panel[off:off+4]
                logp = answer_token_scores(model,chunk)
                observations.extend([(float(logp[i].mean()),float(logp[len(chunk)+i].mean()))
                                     for i in range(len(chunk))])
        checkpoints[label] = dict(distance_from_initializer=d0,distance_from_previous=dp,
                                  chosen_sql_nats_per_token=mean(x for x,_ in observations),
                                  rejected_sql_nats_per_token=mean(y for _,y in observations))
    payload = dict(**elapsed,weights=dict(checked_tokens=len(per_token),mean=mean(per_token),
                                          min=min(per_token),max=max(per_token),by_position=row_stats),
                   peak_bytes=peak,budgets=dict(Counter(r['budget'] for r in panel)),
                   historical=checkpoints,initializer_sha256=INI_SHA,
                   selection_sha256=digest(selection),device=torch.cuda.get_device_name())
    write_json(OUTPUT/'projection-profile.json',payload)
    volume.commit()
    return payload


@app.local_entrypoint()
def main(size: int=24):
    if not 8<=size<=48 or size%8:
        raise ValueError('Use a balanced 8–48 pair smoke profile')
    result = profile.remote(size)
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    (ARTIFACTS/'projection-profile.json').write_text(json.dumps(result,indent=2)+'\n')
    print('GAW_PROFILE',json.dumps(result),flush=True)
