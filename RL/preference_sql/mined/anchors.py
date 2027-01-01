"""Build another disjoint candidate pool focused on ordinary verified SQL skills."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from RL.balanced_opd.build import fixture_insert,lexical_overlaps
from RL.balanced_opd.dataset import Encoder,jsonl,prompt_ids,user_messages
from RL.external_source_profile.final_business.export import templates
from RL.gretel_rl_final.selection import normalize,shingles
from RL.preference_sql.build import audit_pairs,shape
from .build import check_fixture
from .settings import BUDGETS,SEED

GRETEL=(
    ('lecturers','age','salary'),('meteorites','mass','volume'),('lakes','depth','area'),('nurses','age','wage'),
    ('landfills','capacity','weight'),('concerts','attendance','revenue'),('libraries','visitors','books'),
    ('museums','visitors','tickets'),('factories','employees','output'),('bridges','length','height'),
    ('horses','age','weight'),('doctors','age','patients'),('trains','speed','capacity'),
    ('towers','height','floors'),('hospitals','beds','patients'),('schools','students','teachers'),
    ('ponds','depth','area'),('airports','passengers','flights'),('clinics','patients','rooms'),
    ('restaurants','seats','revenue'),('gyms','members','trainers'),('zoos','animals','visitors'),
    ('orchards','trees','yield_kg'),('shipyards','ships','workers'),('bakeries','loaves','staff'),
    ('ranches','horses','cattle'),('galleries','paintings','sculptures'),('campgrounds','sites','visitors'),
    ('antennas','height','power'),('glaciers','depth','area'),('makerspaces','members','machines'),
    ('workshops','desks','members'),
)
SHOP=(
    ('parcels','weight','fee'),('retailers','stores','revenue'),('shippers','deliveries','cost'),
    ('merchants','sales','revenue'),('invoices','amount','tax'),('payments','amount','fee'),
    ('receipts','amount','discount'),('coupons','discount','quantity'),('dealers','sales','stock'),
    ('distributors','stock','cost'),('warehouses','stock','capacity'),('outlets','stock','revenue'),
    ('catalogs','pages','price'),('auctions','bids','price'),('bookings','guests','price'),
    ('trolleys','capacity','price'),('shipments','units','cost'),('freight','weight','cost'),
    ('sellers','sales','stock'),('buyers','purchases','spend'),('subscriptions','price','months'),
    ('memberships','price','months'),('giftcards','balance','value'),('fulfillments','items','fee'),
    ('promotions','discount','budget'),('clearance','price','stock'),('couriers','deliveries','fee'),
    ('vouchers','value','quantity'),('carts','items','amount'),('packages','weight','cost'),
    ('stores','revenue','stock'),('brokers','sales','commission'),
)


def make(style,profile,index,variant):
    table,value,other=profile
    rng=Random(SEED+1021*index+variant+19000*(style=='shop_style'))
    center=rng.randrange(40,85)
    size=33 if index%2 else 41
    rows=[(i,center+i-(size+1)//2,rng.randrange(5,180),('east','west','south')[i%3]) for i in range(1,size+1)]
    rng.shuffle(rows)
    suffix=f' FROM {table}'
    tasks=[(f'How many {table} are there?', 'COUNT(*)', '', len(rows),'unfiltered'),
        (f'What is the average {value} of the {table}?',f'AVG({value})','',center,'average'),
        (f'Find the maximum {other} in the {table} table.',f'MAX({other})','',max(r[2] for r in rows),'max'),
        (f'What is the total {value} for the {table}?',f'SUM({value})','',sum(r[1] for r in rows),'sum'),
        (f"How many {table} are in the west region?",'COUNT(*)'," WHERE region = 'west'",sum(r[3]=='west' for r in rows),'single_filter'),
        (f'What is the {other} for ID 3 in {table}?',other,' WHERE id = 3',next(r[2] for r in rows if r[0]==3),'projection'),
    ]
    if index%2==1:
        tasks.append((f'Find the lowest {value} in {table}.',f'MIN({value})','',min(r[1] for r in rows),'min'))
    ddl=f'CREATE TABLE {table} (id INT, {value} INT, {other} INT, region VARCHAR(16));'
    for i,(question,projection,where,expected,family) in enumerate(tasks):
        eid=f'mined-anchor:{style}:{table}:{i:02}'
        yield dict(example_id=eid,style=style,domain=table,family=family,split='development' if index>=23 else 'train',
            verifier_split='train',question=question,reference_sql='SELECT '+projection+suffix+where,
            expected=[(expected,)],mysql_schema=ddl,fixture_inserts=[fixture_insert(table,rows)],
            fixture='mined-anchor:'+table,database_id='mined-anchor:'+table,rl_eligible=False)


def main():
    root=Path('/private/tmp/sqlgen-mined-preference')
    original=json.loads((root/'candidates.json').read_text())
    f=Path('/private/tmp/sqlgen-final-business/results/frozen')
    archive=json.loads(Path('artifacts/rl/sql-preference-pilot/experiment.json').read_text())['rows']
    protected=jsonl(f/'train.jsonl')+jsonl(f/'validation.jsonl')+archive+original['rows']
    encoder=Encoder('/private/tmp/sqlgen-sft1-probe-tokenizer.json')
    lookup=defaultdict(list)
    all_question=set(); all_sql=set(); all_schemas=set()
    for row in protected:
        text,sql=templates(row)
        lookup[shape(row['reference_sql'])].append(shingles(text))
        all_question.add(text);all_question.add(normalize(row['question']))
        all_sql.add(sql);all_schemas.add(normalize(row['mysql_schema']))
    choices=[]
    for style,profiles in [('gretel_style',GRETEL),('shop_style',SHOP)]:
        for i,profile in enumerate(profiles):
            for j,(a,b) in enumerate(zip(make(style,profile,i,0),make(style,profile,i,1),strict=True)):
                text,sql=templates(a)
                if text in all_question or sql in all_sql or normalize(a['mysql_schema']) in all_schemas:
                    continue
                grams=shingles(text)
                if any(len(grams&g)>=4 and len(grams&g)/len(grams|g)>=.60 for g in lookup[shape(a['reference_sql'])]):
                    continue
                choices.append((a,dict(b,example_id=b['example_id']+':alt'),BUDGETS[0 if j%3!=2 else 1+(i+j)%3]))
    clashes=lexical_overlaps([a for a,b,j in choices],protected)
    rows=[];alternates=[];prompts=[]
    for a,b,budget in choices:
        if a['example_id'] in clashes:
            continue
        for r in (a,b):check_fixture(r)
        a['schema_fingerprint']=sha256(normalize(a['mysql_schema']).encode()).hexdigest()
        a['prompt_variants']={budget_:dict(prompt_ids=prompt_ids(encoder,user_messages(a,budget_))) for budget_ in BUDGETS}
        a['prompt_ids']=a['prompt_variants']['zero']['prompt_ids']
        rows.append(a);alternates.append(b)
        prompts.append(dict(example=a['example_id'],budget=budget,source=a['style'],seed=SEED+60000+len(prompts),
                            ids=a['prompt_variants'][budget]['prompt_ids'],split='train'))
    coverage=audit_pairs(rows,protected,encoder)
    rng=Random(SEED+1);rng.shuffle(prompts)
    raw={k:original[k] for k in ('rl_digest','validation_sha')}
    raw.update(rows=rows,alternates=alternates,prompts=prompts,coverage=coverage)
    (root/'anchors.json').write_text(json.dumps(raw,sort_keys=True)+'\n')
    print('ANCHOR_CANDIDATES',Counter((r['split'],r['style']) for r in rows),coverage)


if __name__=='__main__':
    main()
