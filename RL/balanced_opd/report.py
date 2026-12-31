"""Recompute paired metrics from the private saved transfer rollouts."""

import argparse
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from random import Random
from statistics import mean

panels = ('hard_shop_train', 'heldout_shop_sql', 'heldout_unused_filtered_gretel')

def files(directory):
    for panel in panels:
        before,after=[json.loads((directory/f'{panel}-{tag}.json').read_text())
                      for tag in ('before','after')]
        if len(before)!=len(after):
            raise ValueError('Evaluation counts differ')
        pairs=[]
        for left,right in zip(before,after,strict=True):
            if (left['example'],left['budget'])!=(right['example'],right['budget']):
                raise ValueError('Evaluation pairs differ')
            if len(left['answers'])!=8 or len(right['answers'])!=8:
                raise ValueError('Expected eight rollouts per checkpoint and group')
            if all(g['final_state']!='unresolved' for g in (left,right)):
                pairs.append((left,right))
        yield panel,pairs,len(before)

def metric(rows):
    answers=[a for r in rows for a in r['answers']]
    correct=[sum(a['reward'] for a in r['answers']) for r in rows]
    state=Counter(r['final_state'] for r in rows)
    return dict(pass1=mean(correct)/8,
                pass4=mean(1-comb(8-n,4)/comb(8,4) for n in correct),
                pass8=mean(n>0 for n in correct),
                mixed=state['mixed'], all_wrong=state['all_wrong'], all_correct=state['all_correct'],
                parseable=mean(r['parseable'] for r in answers), truncated=mean(r['truncated'] for r in answers),
                adherent=mean(r['adherent'] for r in answers),
                reasoning=mean(r['reasoning_tokens'] for r in answers if r['reasoning_tokens'] is not None),
                response=mean(r['response_tokens'] for r in answers))

def summarize(pairs,total):
    left,right=zip(*pairs,strict=True)
    transitions=Counter((a['final_state'],b['final_state']) for a,b in pairs)
    clusters=defaultdict(list)
    for a,b in pairs:
        gains=(sum(r['reward'] for r in b['answers'])-sum(r['reward'] for r in a['answers']))/8
        clusters[a['example']].append(gains)
    observations=tuple(map(mean,clusters.values()))
    rng=Random(180075)
    simulated=sorted(mean(rng.choices(observations,k=len(observations))) for _ in range(3000))
    return dict(paired_scored=len(pairs),total=total,questions=len(observations),
                before=metric(left),after=metric(right),
                recovered=transitions['all_wrong','all_correct']+transitions['all_wrong','mixed'],
                lost=transitions['all_correct','all_wrong']+transitions['mixed','all_wrong'],
                rescued_into_mixed=transitions['all_wrong','mixed'],
                pass1_question_cluster_bootstrap_interval=[simulated[75],simulated[2924]])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Directory with paired before/after rollout JSON')
    args = parser.parse_args()
    panel_rows=list(files(args.directory))
    summaries={name:summarize(pairs,total) for name,pairs,total in panel_rows}
    heldout=[(p,n) for k,p,n in panel_rows if k.startswith('heldout_')]
    summaries['heldout_combined']=summarize([p for rows,_ in heldout for p in rows],sum(n for _,n in heldout))
    (args.directory/'transfer-metrics.json').write_text(json.dumps(summaries,indent=2)+'\n')
    for label,panel in summaries.items():
        before,after=panel['before'],panel['after']
        print(label,panel['paired_scored'], f"{panel['recovered']} gained {panel['lost']} lost",
              {k:(round(before[k],4),round(after[k],4)) for k in
               ['pass1','pass4','pass8','mixed','all_wrong','parseable','truncated']},
              panel['pass1_question_cluster_bootstrap_interval'])


if __name__ == '__main__':
    main()
