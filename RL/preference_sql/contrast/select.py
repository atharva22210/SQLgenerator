"""Select genuine near misses and verified replay under the original budgets."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from random import Random

import modal

from RL.balanced_opd.dataset import Encoder
from RL.baseline_goldilocks.common import TOKENIZER, volume, write_json
from RL.preference_sql.mined.select import pack
from RL.verifier.launch import image as cpu_image
from .pairing import compatible, repair_pair
from .settings import BUDGETS, OUT, SEED, STYLES, TARGET

app=modal.App('sqlgen-contrast-rpo-selection')

def options(bundle, groups, tok):
    """Use a verified majority-correct sample as replay context, with no target label."""
    by_cell=defaultdict(list)
    development=[]
    seeds={r['example']:r['seed'] for r in bundle['prompts']}
    for case in bundle['rows']:
        group=groups[case['example_id']]
        budget=group['budget']
        if case['split']=='development':
            development.append(dict(example=case['example_id'],budget=budget,source=case['style'],
                                    family=case['family'],family_id=case['family_id'],split='train',
                                    ids=case['prompt_variants'][budget]['prompt_ids'],seed=seeds[case['example_id']]))
            continue
        answers=[dict(a,draw=i) for i,a in enumerate(group['answers'])]
        if case['bucket']=='replay':
            hits=sum(a['reward']==1 for a in answers)
            if hits<2:
                continue
            packed=[pack(tok,case,group,a,authored=False) for a in answers if a['reward']==1]
            valid=[a for a in packed if a is not None]
            if valid:
                anchor=min(valid,key=lambda p:len(p['chosen_ids']))
                # KL compares full distributions on this verified reference
                # trajectory. We never treat the trajectory tokens as labels.
                row=dict(example_id=case['example_id'],budget=budget,style=case['style'],bucket='replay',
                         family=case['family'],family_id=case['family_id'],prompt_ids=anchor['prompt_ids'],
                         context_ids=anchor['chosen_ids'],rank_source=anchor['rank_source'][1],replay_correct=hits)
                by_cell[case['style'],budget,'replay'].append(row)
        else:
            pairs=[repair_pair(tok,case,group,a) for a in answers]
            valid=[p for p in pairs if p is not None]
            if valid:
                by_cell[case['style'],budget,case['bucket']].append(max(valid,key=lambda p:p['similarity']))
    return by_cell,development


def choose(rows, limit, rng):
    """Prefer variety in family, schema, and question before adding repeats."""
    rng.shuffle(rows)
    families=defaultdict(list)
    for row in rows:
        families[row['family']].append(row)
    output=[]
    seen=Counter()
    while len(output)<limit and families:
        for skill in list(families):
            choices=families[skill]
            index=min(range(len(choices)),key=lambda i:(seen[choices[i]['family_id']],-choices[i].get('replay_correct',0)))
            row=choices.pop(index)
            seen[row['family_id']]+=1
            output.append(row)
            if not choices:
                del families[skill]
            if len(output)==limit:
                break
    return output


@app.function(image=cpu_image,
              cpu=4,memory=8192,timeout=500,volumes={'/vol':volume})
def select(receipt):
    """Lock an equal-Gretel/Shop pilot with evidence available in all budgets."""
    volume.reload()
    raw=(OUT/'candidates.json').read_bytes()
    if sha256(raw).hexdigest()!=receipt['candidate_sha256']:
        raise ValueError('Mining and verifier disagree on the candidate set')
    bundle=json.loads(raw)
    groups={}
    for path in sorted((OUT/'mined').glob('lane-*/part-*.json')):
        for row in json.loads(path.read_text()):
            if row['example'] in groups:
                raise ValueError('Duplicate mining result')
            groups[row['example']]=row
    if set(groups)!={r['example_id'] for r in bundle['rows']}:
        raise ValueError('Incomplete candidate mining')
    conditioned=set()
    for path in [p for phase in ('conditioned','refined') for p in sorted((OUT/phase).glob('lane-*/part-*.json'))]:
        for row in json.loads(path.read_text()):
            eid=row['example']
            identity=(path.parents[1].name,eid)
            if identity in conditioned or groups[eid]['budget']!=row['budget']:
                raise ValueError('Conditional mining does not match the original sample group')
            conditioned.add(identity)
            groups[eid]['answers'].extend(row['answers'])
    inputs,dev=options(bundle,groups,Encoder(TOKENIZER/'tokenizer.json').tokenizer)
    rng=Random(SEED)
    selected=[]
    shortages={}
    availability={}
    for bucket,target in TARGET.items():
        for budget in BUDGETS:
            count=min([target]+[len(inputs[s,budget,bucket]) for s in STYLES])
            for style in STYLES:
                label=f'{style}/{budget}/{bucket}'
                availability[label]=len(inputs[style,budget,bucket])
                if count<target:
                    shortages[label]=target-count
                selected.extend(choose(inputs[style,budget,bucket],count,rng))
    counts=Counter((r['style'],r['budget'],r['bucket']) for r in selected)
    audit=dict(availability=availability, selected={'/'.join(k):v for k,v in counts.items()},
               shortages=shortages, training_rows=len(selected), dev_rows=len(dev),
               conditional_mining_candidates=len(conditioned),
               pair_contexts=dict(Counter(r['sample_mode'] for r in selected if r['bucket']!='replay')),
               replay_groups=dict(Counter(str(r['replay_correct']) for r in selected if r['bucket']=='replay')),
               candidate_sha256=receipt['candidate_sha256'])
    # At least four pairs and four replay contexts in every source/budget
    # make the pilot an actual four-budget comparison rather than a nominal one.
    audit['launchable']=all(sum(counts[s,b,k] for k in ('repair','contrast'))>=4 and counts[s,b,'replay']>=4
                            for s in STYLES for b in BUDGETS)
    rng.shuffle(selected)
    write_json(OUT/'selection.json',dict(rows=selected,development=dev,audit=audit))
    volume.commit()
    print('CONTRAST_SELECTION',json.dumps(audit),flush=True)
    return audit
