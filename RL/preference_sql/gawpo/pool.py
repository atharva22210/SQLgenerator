"""Freeze verified pairs, reserve positives, and schedule a diverse active block."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import modal

from RL.baseline_goldilocks.common import TOKENIZER,volume,write_json
from RL.verifier.launch import image
from .coverage import classify,shape
from .mine import MOUNT,PAYLOAD
from .settings import CONFIG, INI_SHA, OUTPUT, PREVIOUS

app=modal.App('sqlgen-gawpo-pool')
TARGETS=dict(identifiers=1650,expressions_aggregations_joins=1400,predicate_values=1400,
             clause_keywords=600,comparison_operators=600,logical_operators=200,syntax=150)
# In mixed edits, give the question to one of its actual documented families.
# Trace all secondary changes separately to make sampling coverage inspectable.
SET_OF_TARGETS=set(TARGETS)


def tags(row):
    return {family+'/'+subtype for family,subtype,*_ in row['changes']}


def pick_focus(row,charges,subcharges):
    eligible=[(tag.split('/')[0],tag) for tag in tags(row) if tag.split('/')[0] in SET_OF_TARGETS]
    if not eligible:
        return ('syntax','syntax/incomplete') if row['primary']=='syntax' else ('unclassified','unclassified')
    return min(eligible,key=lambda x:(charges[x[0]]/TARGETS[x[0]],subcharges[x[1]],x))


def mark(row,charges,subcharges):
    group,tag=pick_focus(row,charges,subcharges)
    charges[group]+=1
    subcharges[tag]+=1
    return dict(row,focus_family=group,focus_tag=tag)


def archive(tokenizer):
    """Retain the existing verified pool, including its useful WHERE examples."""
    from .token_tags import annotate

    old=json.loads((PREVIOUS/'selection.json').read_text())
    pairs=[]
    replay={}
    for row in old['rows']:
        eid=row['example_id']
        if row['bucket']=='replay':
            replay.setdefault(eid,row)
            continue
        main,changed=classify(row['rejected_sql'],row['chosen_sql'])
        pairs.append(annotate(dict(row,primary=main,changes=changed,chosen_source='archived_verified',
                                   provenance=dict(policy_sha256=INI_SHA,prefix_conditioned=row['sample_mode']!='free')),
                              tokenizer))
    return pairs,list(replay.values())


def add_mining(run_names, expected_sha):
    """Read each completed native shard exactly once and verify its provenance."""
    eligible=defaultdict(list)
    replay={}
    profiles={}
    for run in run_names:
        root=OUTPUT/'mine'/run
        for folder in sorted(root.glob('lane-*')):
            receipt=folder/'finished.json'
            if not receipt.exists():
                raise ValueError(f'Incomplete mining lane {folder}')
            summary=json.loads(receipt.read_text())
            if summary['candidate_sha256']!=expected_sha:
                raise ValueError('Mining used a different candidate release')
            profiles[str(folder.relative_to(OUTPUT))]=summary
            for path in sorted(folder.glob('part-*.json')):
                part=json.loads(path.read_text())
                if part['policy_sha256']!=summary['policy_sha256'] or part['candidate_sha256']!=expected_sha:
                    raise ValueError('Mining part changed policy or fixture identity')
                for r in part['pairs']:
                    if r['native_proof']['chosen']!=[1,1] or r['native_proof']['rejected']!=[0,0]:
                        raise ValueError('Unverified mined preference')
                    eligible[r['example_id']].append(r)
                for r in part['replay']:
                    if r['native']==[1,1]:
                        replay.setdefault(r['example_id'],r)
    return eligible,replay,profiles


def balanced(initial, additions, target):
    """Prefer underrepresented realized edits, excluding repeated questions."""
    charges,subcharges=Counter(),Counter()
    selected=[mark(row,charges,subcharges) for row in initial]
    known={r['example_id'] for r in initial}
    family_counts=Counter(r['family_id'] for r in initial)
    budget_counts=Counter(r['budget'] for r in initial)
    style_counts=Counter(r['style'] for r in initial)
    source_priority={'natural':0,'minimal_repair':1,'archived_verified':2,'verified_reference':3}
    pool=defaultdict(list)
    queue={}
    for eid,choices in additions.items():
        if eid in known:
            continue
        for row in choices:
            for tag in sorted(tags(row)):
                category=tag.split('/')[0]
                if category in SET_OF_TARGETS:
                    pool[category,tag].append(row)
    rng=Random(CONFIG['seed'])
    for k,rows in sorted(pool.items()):
        rng.shuffle(rows)
        rows.sort(key=lambda r:(r['sample_mode']!='free',source_priority[r['chosen_source']],
                                len(r['changes'])))
        queue[k]=iter(rows)
    current={k:next(it,None) for k,it in queue.items()}
    while len(selected)<target:
        best=[]
        for k,row in current.items():
            # A query may be offered by several subcategories. Drop it once
            # across all queues, preserving a unique optimizer example.
            while row and (row['example_id'] in known or family_counts[row['family_id']]>=4 or
                           (k[0]=='syntax' and charges['syntax']>=max(20,target//20))):
                row=next(queue[k],None)
            current[k]=row
            if row is not None:
                cost=(charges[k[0]]/TARGETS[k[0]],subcharges[k[1]],style_counts[row['style']],
                      budget_counts[row['budget']],family_counts[row['family_id']],k)
                best.append((cost,k,row))
        if not best:break
        _,key,row=min(best,key=lambda x:x[0])
        charges[key[0]]+=1
        subcharges[key[1]]+=1
        row=dict(row,focus_family=key[0],focus_tag=key[1])
        selected.append(row)
        known.add(row['example_id'])
        family_counts[row['family_id']]+=1
        budget_counts[row['budget']]+=1
        style_counts[row['style']]+=1
        current[key]=next(queue[key],None)
    return selected,charges,subcharges


@app.function(image=image.add_local_file(str(PAYLOAD),str(MOUNT)),cpu=6,memory=12288,
              timeout=420,volumes={'/vol':volume},block_network=True)
def freeze(runs,target=6000):
    """Freeze the validated release and report where expansion is still needed."""
    from tokenizers import Tokenizer
    from .token_tags import annotate

    volume.reload()
    raw=MOUNT.read_bytes()
    data=json.loads(gzip.decompress(raw))
    from RL.preference_sql.settings import BASELINE
    from RL.preference_sql.judge import frozen_plan

    source=data['audit']
    _,_,plan=frozen_plan()
    if (source['overlaps']!=0 or source['frozen_rl_digest']!=plan['digest'] or
            sha256((BASELINE/'manifest.json').read_bytes()).hexdigest()!=data['validation_sha']):
        raise ValueError('Candidate data did not pass the frozen overlap audit')
    identity=sha256(raw).hexdigest()
    frozen=OUTPUT/'initial-selection.json'
    keys=('pairs','preserved_pairs','replay','focus','focus_subcategories','mining_modes','schemas','budgets')
    if frozen.is_file():
        prior=json.loads(frozen.read_text())['audit']
        if (prior['candidate_sha256']!=identity or prior['target']!=target or
                set(prior.get('mined_runs',runs))!=set(runs)):
            raise ValueError('This experiment already has a different frozen initial selection')
        return {k:prior[k] for k in keys}
    tokenizer=Tokenizer.from_file(str(TOKENIZER/'tokenizer.json'))
    archived,old_replay=archive(tokenizer)
    additions,new_replay,profiles=add_mining(runs,identity)
    pairs,counts,subcounts=balanced(archived,additions,target)
    chosen={p['example_id'] for p in pairs}
    replay={r['example_id']:r for r in old_replay}
    replay.update({eid:r for eid,r in new_replay.items() if eid not in chosen})
    pairs=[annotate(r,tokenizer) if 'token_roles' not in r else r for r in pairs]
    by_family={}
    for family in sorted(counts):
        chosen_rows=[r for r in pairs if r['focus_family']==family]
        by_family[family]=dict(pairs=len(chosen_rows),
            distinct_questions=len({r['example_id'] for r in chosen_rows}),
            schemas=len({r['family_id'] for r in chosen_rows}),
            query_structures=len({shape(r['chosen_sql']) for r in chosen_rows}),
            by_budget=dict(Counter(r['budget'] for r in chosen_rows)),
            by_source=dict(Counter(r['style'] for r in chosen_rows)),
            by_mining_mode=dict(Counter(r['sample_mode'] for r in chosen_rows)))
    audit=dict(target=target,pairs=len(pairs),preserved_pairs=len(archived),coverage_by_family=by_family,
               added_unique=len(pairs)-len(archived),replay=len(replay),focus=dict(counts),
               focus_subcategories=dict(subcounts),mining_modes=dict(Counter(p['sample_mode'] for p in pairs)),
               chosen_modes=dict(Counter(p['chosen_source'] for p in pairs)),
               schemas=len({p['family_id'] for p in pairs}),
               budgets=dict(Counter(p['budget'] for p in pairs)),
               styles=dict(Counter(p['style'] for p in pairs)),
               native_profiles=profiles,mined_runs=list(runs),candidate_sha256=identity,candidate_audit=source,
               subcategories=dict(Counter(tag for row in pairs for tag in tags(row))))
    policy_steps={p['provenance']['policy_sha256'] for p in pairs}
    if policy_steps!={INI_SHA}:
        raise ValueError('Initial preferences may only use the step-8 miner')
    write_json(frozen,dict(pairs=pairs,replay=list(replay.values()),audit=audit))
    # Save native fixture records for every pair/replay prompt in the active
    # release so subsequent rounds can reconstruct both scopes exactly.
    keys=chosen|set(replay)
    write_json(OUTPUT/'initial-fixtures.json',dict(rows=[r for r in data['rows'] if r['example_id'] in keys],
                     alternates=[r for r in data['alternates'] if r['example_id'].removesuffix(':alt') in keys]))
    write_json(OUTPUT/'coverage-receipt.json',audit)
    volume.commit()
    return {k:audit[k] for k in keys}


def plan_block(initial,proposals=None,block_index=0,cap=20):
    """Prepare 8 unique preferences and 8 verified replay examples per update."""
    rng=Random(CONFIG['seed']+block_index)
    pairs=list(initial['pairs'])
    if proposals is not None:
        fixed={r['example_id']:r for r in pairs}
        latest=[]
        refreshed=[]
        for eid,rows in proposals.items():
            old=fixed.get(eid)
            if not old:
                continue
            options=[r for r in rows if r['chosen_ids']==old['chosen_ids'] and r['sample_mode']=='free']
            if options:
                best=min(options,key=lambda r:(r['primary'] in ('syntax','unclassified'),len(r['changes'])))
                latest.append(best)
                refreshed.append(eid)
        if len(latest)<max(8,int(8*cap*.5)):
            raise ValueError('Too few verified fresh negatives to sustain this refresh')
        # Reserve roughly one quarter of each learner block for older useful
        # negatives, including rare categories that are hard to remine.
        rng.shuffle(pairs)
        old=[r for r in pairs if r['example_id'] not in set(refreshed)]
        pairs,_a,_b=balanced([], {r['example_id']:[r] for r in latest},6*cap)
        if len(pairs)<6*cap:
            raise ValueError('The fresh block cannot support the requested coverage')
        used={r['example_id'] for r in pairs}
        keep,_a,_b=balanced([], {r['example_id']:[r] for r in old if r['example_id'] not in used},2*cap)
        pairs+=keep
    else:
        pairs,_a,_b=balanced([], {r['example_id']:[r] for r in pairs},8*cap)
    if len(pairs)!=8*cap:
        raise ValueError('Verified pool is insufficient for this learner block')
    replay=list(initial['replay'])
    if len(replay)<8*cap:
        raise ValueError('Replay coverage is too small for eight unique anchors per update')
    # Round-robin replay budgets/skills, preserving unique contexts.
    strata=defaultdict(list)
    for r in replay:
        strata[r['style'],r['budget'],r['family']].append(r)
    for group in strata.values():rng.shuffle(group)
    chosen_replay=[]
    while len(chosen_replay)<8*cap:
        for key in list(strata):
            chosen_replay.append(strata[key].pop())
            if not strata[key]:del strata[key]
            if len(chosen_replay)==8*cap:break
    rng.shuffle(pairs)
    return dict(pairs=pairs,replay=chosen_replay,batches=[
        dict(pairs=[r['example_id'] for r in pairs[i:i+8]],
             replay=[r['example_id'] for r in chosen_replay[i:i+8]]) for i in range(0,len(pairs),8)])
