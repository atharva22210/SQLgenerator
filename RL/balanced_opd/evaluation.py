"""Paired rollout evaluation shared by distillation and validation."""

import json
from statistics import mean

from RL.baseline_goldilocks.common import volume, write_json
from RL.baseline_goldilocks.metrics import pass_at_k
from RL.full_cycle.diagnostics import rollout_evidence
from RL.full_cycle.plan import CAPS, reward_state
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.stream import generate


def sample_panel(llm, score, panel, count, path, check):
    """Keep matched checkpoint evaluations on their own, graded split."""
    if path.is_file():
        records=json.loads(path.read_text())
    else:
        records=[]
        for offset in range(0,len(panel),32):
            check()
            rows=[dict(row) for row in panel[offset:offset+32]]
            splits={row['split'] for row in rows}
            if len(splits)!=1:
                raise ValueError('Batch crosses verifier splits')
            generate(llm,rows,0,score,limit=CAPS,samples=count,split=rows[0]['split'])
            for row in rows:
                row['initial_state']=reward_state(row['answers'])
            records.extend(rollout_evidence(rows,retain_tokens=True))
        if llm.llm_engine.reset_prefix_cache() is False:
            raise ValueError('Sampler prefix cache failed to reset')
        write_json(path,records)
        volume.commit()
    def identity(row):
        return row['example'], row['budget']
    if list(map(identity,records))!=list(map(identity,panel)):
        raise ValueError('Evaluated prompts differ from frozen panel')
    return records


def pair_report(before, after):
    """Compare exact matched groups; verifier outages stay outside the denominator."""
    pairs = [(a,b) for a,b in zip(before,after,strict=True)
             if a['final_state']!='unresolved' and b['final_state']!='unresolved']
    if not pairs:
        return dict(groups=len(before),paired_scored=0)
    k=len(pairs[0][0]['answers'])
    counts=[tuple(sum(a['reward'] for a in row['answers']) for row in pair) for pair in pairs]
    slots={}
    for index,name in enumerate(('before','after')):
        hits=[pair[index] for pair in counts]
        slots[name]=dict(pass_at_1=mean(hits)/k,
                         pass_at_4=mean(pass_at_k(c,k,4) for c in hits),
                         solved=sum(c>0 for c in hits),
                         mixed=sum(0<c<k for c in hits))
    slots.update(groups=len(before),paired_scored=len(pairs),
                 recovered=sum(a==0 and b>0 for a,b in counts),
                 previously_unsolved=sum(a==0 for a,b in counts),
                 lost=sum(a>0 and b==0 for a,b in counts))
    return slots
