"""Sample unrestricted SQL from a frozen policy and retain its exact tokens."""

from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import time

import modal

from RL.baseline_goldilocks.common import digest,volume,write_json
from RL.full_cycle.plan import CAPS
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.gpu import runtime
from RL.preference_sql.localized.scale.gpu import anchored_deck,generate
from RL.preference_sql.mined.evaluate import load_sampler
from RL.preference_sql.settings import INITIAL
from .settings import LOCAL,OUTPUT,INI_SHA

PAYLOAD = LOCAL/'candidates.json.gz'
MOUNT = Path('/mnt/gawpo-candidates.json.gz')
app = modal.App('sqlgen-gawpo-unrestricted-mining')


def candidate_panel(bundle, lane, lanes, limit, focus=()):
    """Keep fixture families together and interleave skills and both styles."""
    families = {r['example_id']:r['family_id'] for r in bundle['rows']}
    grouped = defaultdict(list)
    for p in bundle['prompts']:
        if focus and p['example'] not in focus:
            continue
        family = families[p['example']]
        assigned = int.from_bytes(sha256(family.encode()).digest()[:4],'big')%lanes
        if lane==assigned:
            grouped[p['source'],family.split(':')[2]].append(p)
    rng=Random(18323)
    for group in grouped.values():rng.shuffle(group)
    rows=[]
    while grouped:
        for name in list(grouped):
            rows.append(grouped[name].pop())
            if not grouped[name]:del grouped[name]
            if limit and len(rows)==limit:return rows
    return rows


@app.function(image=runtime.add_local_file(str(PAYLOAD),str(MOUNT)),gpu='A10',cpu=(2,4),memory=16384,
              timeout=9600,startup_timeout=420,volumes={'/vol':volume},retries=0,
              single_use_containers=True,max_containers=4)
def mine(score,receipt,run,lane,lanes,limit,samples,checkpoint=None,identity=None,focus=(),conditioned=False):
    """Return verified pair proposals and authentic correct replay candidates."""
    from tokenizers import Tokenizer
    from RL.baseline_goldilocks.common import TOKENIZER

    volume.reload()
    raw=MOUNT.read_bytes()
    if receipt['sha256']!=sha256(raw).hexdigest() or digest(INITIAL)!=INI_SHA:
        raise ValueError('Mining assets do not match verified candidate/reference identities')
    bundle=json.loads(gzip.decompress(raw))
    panel=candidate_panel(bundle,lane,lanes,limit,focus)
    path=Path(checkpoint) if checkpoint else INITIAL
    policy_sha=digest(path)
    llm,_=load_sampler(path,identity)
    target=OUTPUT/'mine'/run/f'lane-{lane:02}'
    tokenizer=Tokenizer.from_file(str(TOKENIZER/'tokenizer.json')) if conditioned else None
    seed_bump=int(sha256((run+policy_sha).encode()).hexdigest()[:7],16)
    started=time.monotonic()
    mined=0
    replay=0
    for offset in range(0,len(panel),48):
        rows=panel[offset:offset+48]
        part=target/f'part-{offset:05}.json'
        ids=[r['example'] for r in rows]
        if part.exists():
            saved=json.loads(part.read_text())
            if saved['panel']!=ids or saved['policy_sha256']!=policy_sha or saved['candidate_sha256']!=receipt['sha256']:
                raise ValueError('A resumable mining shard contains different prompts or policy')
        else:
            response=generate(llm,rows,samples=samples,bump=seed_bump,capped=run!='smoke')
            payload=[dict(example=row['example'],budget=row['budget'],answers=out)
                     for row,out in zip(rows,response,strict=True)]
            verified=score.remote(payload,dict(checkpoint=str(path),policy_sha256=policy_sha,temperature=1.,
                                               attempts=samples,prefix_conditioned=False,
                                               high_mining_response_cap=CAPS['high'] if run=='smoke' else 160))
            if conditioned:
                have={r['example_id'] for r in verified['pairs']}
                extra,prefixes=anchored_deck(rows,response,have,tokenizer,anchored=True)
                if extra:
                    generated=generate(llm,extra,samples=samples,bump=seed_bump+190_071,prefix=prefixes)
                    follow=[dict(example=row['example'],budget=row['budget'],answers=reply)
                            for row,reply in zip(extra,generated,strict=True)]
                    additions=score.remote(follow,dict(checkpoint=str(path),policy_sha256=policy_sha,
                                                       temperature=1.,attempts=samples,prefix_conditioned=True))
                    verified['pairs'].extend(additions['pairs'])
            saved=dict(verified,panel=ids,policy_sha256=policy_sha,candidate_sha256=receipt['sha256'])
            write_json(part,saved)
            volume.commit()
        mined+=len(saved['pairs'])
        replay+=len(saved['replay'])
        print('GAW_MINING',run,lane,min(offset+48,len(panel)),len(panel),mined,replay,flush=True)
    result=dict(rows=len(panel),pairs=mined,replay=replay,seconds=time.monotonic()-started,
                policy_sha256=policy_sha,candidate_sha256=receipt['sha256'],native=receipt)
    write_json(target/'finished.json',result)
    volume.commit()
    return result
