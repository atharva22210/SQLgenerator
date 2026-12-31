"""Build cross-domain SQL practice with independent fixture oracles."""
import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
from random import Random
import sqlite3

from RL.full_cycle.plan import BUDGETS, cycle_plan
from RL.gretel_rl_final.selection import CandidateOverlap
from .dataset import Encoder, audit, demo_teacher_prompt, jsonl, literal, normalize, prompt_ids, templates, user_messages
from .repair import verified_assistant_context

DOMAINS = (
    ('clients','invoices','client','invoice'), ('patients','appointments','patient','appointment'),
    ('students','enrollments','student','enrollment'), ('drivers','deliveries','driver','delivery'),
    ('readers','loans','reader','loan'), ('vendors','inspections','vendor','inspection'),
    ('visitors','bookings','visitor','booking'), ('residents','requests','resident','request'),
    ('subscribers','tickets','subscriber','ticket'), ('athletes','registrations','athlete','registration'),
)
DISTRICTS=('central','east','north','west')
LEVELS=('standard','premium')
STATUSES=('completed','cancelled','pending')
CHANNELS=('online','phone','desk')
FAMILIES=('projection','simple_filter','date_status','combined_filters','distinct_join',
          'join_aggregation','grouping','join_grouping','top_n','anti_join','having','null_filter')


def fixture_insert(table, rows):
    values=(','.join('NULL' if cell is None else literal(cell) for cell in row) for row in rows)
    return f'INSERT INTO {table} VALUES '+','.join(f'({value})' for value in values)


def task_rows(index, variant):
    """Create native SQL rows, independent Python results, and targeted bad queries."""
    people,events,person,event=DOMAINS[index]
    pid,eid=person+'_id',event+'_id'
    rng=Random(412301+index*512+variant)
    roster=[(i,DISTRICTS[i%4],LEVELS[(i//4)%2]) for i in range(1,41)]
    rates={i:(d,t) for i,d,t in roster}
    # Some parent IDs deliberately never occur. Repeated matches matter for
    # DISTINCT and join aggregation. Independently sampled dates test both bounds.
    items=[]
    for i in range(1,329):
        if i <= 4:
            day=('2025-03-31','2025-04-01','2025-04-30','2025-05-01')[i-1]
        else:
            day=(date(2025,2,1)+timedelta(days=rng.randrange(142))).isoformat()
        key=rng.randrange(1,37)
        status=rng.choice(STATUSES) if i>4 else 'completed'
        channel=rng.choice(CHANNELS)
        amount=rng.randrange(5,157)
        closed=day if status=='completed' or (status=='cancelled' and i%3) else None
        items.append((i,key,day,status,channel,amount,closed))
    rng.shuffle(items)
    schema_p=f'CREATE TABLE {people} ({pid} INT, district VARCHAR(12), tier VARCHAR(12));'
    schema_e=(f'CREATE TABLE {events} ({eid} INT, {pid} INT, activity_date DATE, status VARCHAR(12), '
              'channel VARCHAR(12), amount INT, closed_date DATE);')
    fixture={people:fixture_insert(people,roster),events:fixture_insert(events,items)}
    joint=f'FROM {events} e JOIN {people} p ON e.{pid} = p.{pid}'
    april="activity_date >= '2025-04-01' AND activity_date < '2025-05-01'"
    is_april=lambda e: '2025-04-01'<=e[2]<'2025-05-01'
    only_april=[e for e in items if is_april(e)]
    group=defaultdict(int)
    for e in items:
        if e[3]=='completed':
            group[rates[e[1]][0]]+=e[5]
    status_totals=Counter(e[3] for e in items)
    # Each tuple specifies a question, reference, Python oracle, a plausible
    # incorrect query and required tables. Both fixtures must reject the mutant.
    tasks=[
        (f'Show the {eid} and amount for {event} records entered by phone. Sort by {eid}.',
         f"SELECT {eid}, amount FROM {events} WHERE channel = 'phone' ORDER BY {eid}",
         sorted((e[0],e[5]) for e in items if e[4]=='phone'), ("channel = 'phone'","channel = 'desk'"),(events,)),
        (f'How many {event} records have pending status?',
         f"SELECT COUNT(*) FROM {events} WHERE status = 'pending'",
         [(sum(e[3]=='pending' for e in items),)],("status = 'pending'","status = 'completed'"),(events,)),
        (f'Count the completed {event} records with an activity date in April 2025.',
         f"SELECT COUNT(*) FROM {events} WHERE {april} AND status = 'completed'",
         [(sum(e[3]=='completed' for e in only_april),)],(april,"activity_date >= '2025-04-01'"),(events,)),
        (f'What is the total amount for cancelled {event} records entered online with an amount above 50?',
         f"SELECT SUM(amount) FROM {events} WHERE status = 'cancelled' AND channel = 'online' AND amount > 50",
         [(sum(e[5] for e in items if e[3]=='cancelled' and e[4]=='online' and e[5]>50),)],
         ("AND channel = 'online'",''),(events,)),
        (f'How many different {person} IDs in the north district have a completed {event} record?',
         f"SELECT COUNT(DISTINCT p.{pid}) {joint} WHERE p.district = 'north' AND e.status = 'completed'",
         [(len({e[1] for e in items if rates[e[1]][0]=='north' and e[3]=='completed'}),)],
         (f'COUNT(DISTINCT p.{pid})','COUNT(*)'),(people,events)),
        (f'Total the amount of {event} records in April 2025 for {person} IDs on the premium tier.',
         f"SELECT SUM(e.amount) {joint} WHERE {april} AND p.tier = 'premium'",
         [(sum(e[5] for e in only_april if rates[e[1]][1]=='premium'),)],
         ("p.tier = 'premium'","p.tier = 'standard'"),(people,events)),
        (f'For each channel, return the channel and number of cancelled {event} records. Sort by channel.',
         f"SELECT channel, COUNT(*) FROM {events} WHERE status = 'cancelled' GROUP BY channel ORDER BY channel",
         sorted(Counter(e[4] for e in items if e[3]=='cancelled').items()),
         ("WHERE status = 'cancelled'",''),(events,)),
        (f'Show each district with completed {event} records and their total amount. Sort by district.',
         f"SELECT p.district, SUM(e.amount) {joint} WHERE e.status = 'completed' GROUP BY p.district ORDER BY p.district",
         sorted(group.items()),("WHERE e.status = 'completed'",''),(people,events)),
        (f'Show the {eid} and amount of the five pending {event} records with the highest amount. Order by amount descending, breaking ties by smaller {eid}.',
         f"SELECT {eid}, amount FROM {events} WHERE status = 'pending' ORDER BY amount DESC, {eid} ASC LIMIT 5",
         sorted(((e[0],e[5]) for e in items if e[3]=='pending'),key=lambda v:(-v[1],v[0]))[:5],
         ('amount DESC','amount ASC'),(events,)),
        (f'List the {person} IDs in the west district that have no completed {event} records. Sort by {pid}.',
         f"SELECT p.{pid} FROM {people} p WHERE p.district = 'west' AND NOT EXISTS (SELECT 1 FROM {events} e WHERE e.{pid} = p.{pid} AND e.status = 'completed') ORDER BY p.{pid}",
         [(i,) for i,d,_ in roster if d=='west' and not any(e[1]==i and e[3]=='completed' for e in items)],
         ('NOT EXISTS','EXISTS'),(people,events)),
        (f'List each {event} status and its record count, keeping only statuses with more than 80 records. Sort by status.',
         f"SELECT status, COUNT(*) FROM {events} GROUP BY status HAVING COUNT(*) > 80 ORDER BY status",
         sorted((k,n) for k,n in status_totals.items() if n>80),
         ('HAVING COUNT(*) > 80','HAVING COUNT(*) > 150'),(events,)),
        (f'Count the cancelled {event} records whose closed date is missing.',
         f"SELECT COUNT(*) FROM {events} WHERE status = 'cancelled' AND closed_date IS NULL",
         [(sum(e[3]=='cancelled' and e[6] is None for e in items),)],
         ('closed_date IS NULL','closed_date IS NOT NULL'),(events,)),
    ]
    schemas={people:schema_p,events:schema_e}
    with sqlite3.connect(':memory:') as db:
        db.executescript('\n'.join(schemas.values()))
        for t,rows in ((people,roster),(events,items)):
            db.executemany(f'INSERT INTO {t} VALUES ({",".join("?"*len(rows[0]))})',rows)
        for family,(question,sql,expected,(old,new),tables) in zip(FAMILIES,tasks,strict=True):
            mutate=sql.replace(old,new,1)
            if (not expected or expected==[(0,)] or mutate==sql or
                    db.execute(sql).fetchall()!=expected or db.execute(mutate).fetchall()==expected):
                raise ValueError(f'Oracle or fixture strength failed for {people}/{family}/{variant}')
            yield dict(question=question, reference_sql=sql, expected=expected, mutant=mutate,
                       family=family, database_id=f'balanced-opd:{people}',
                       mysql_schema='\n'.join(schemas[t] for t in tables),
                       fixture_inserts=[fixture[t] for t in tables])


def protected_key(row):
    """Fingerprint question and SQL separately, so either kind of overlap fails."""
    q,sql=templates(row)
    return dict(example_id=row['example_id'],question=normalize(row['question']),
                question_template=q,sql_template=sql,database_id=row.get('database_id'),
                schema_fingerprint=row.get('schema_fingerprint'),rl_eligible=False)


def lexical_overlaps(candidates, protected):
    """Screen raw and SQL-literal-masked questions by word-trigram similarity."""
    overlaps={}
    for masked in (False,True):
        def text(row):
            return templates(row)[0] if masked else row['question']
        check=CandidateOverlap({r['example_id']:text(r) for r in candidates})
        for row in protected:
            check.observe(text(row),'frozen_rl_or_staged_shop')
        overlaps.update(check.hits)
    return overlaps


def unique_replay(source, count, rng):
    """Pick familiar forms across domains and budgets from the certified reserve."""
    groups=defaultdict(list)
    for r in source:
        if r['purpose']=='distill':
            groups[r['budget']].append(r)
    return [dict(r,purpose='anchor') for budget in BUDGETS for r in rng.sample(groups[budget],count//4)]


def build(reserve, frozen, staged_shop, tokenizer_file, out):
    """Assemble prompts from archived screening, frozen RL rows and synthetic fixtures."""
    screened=json.loads(reserve.read_text())
    train,held=[jsonl(frozen/(s+'.jsonl')) for s in ('train','validation')]
    staged=jsonl(staged_shop)
    encoder=Encoder(tokenizer_file)
    plan=cycle_plan(train,held)
    rng=Random(808244)
    synthetic=[]
    twins=[]
    for i in range(len(DOMAINS)):
        base=list(task_rows(i,0))
        alt=list(task_rows(i,1))
        for j,(r,twin) in enumerate(zip(base,alt,strict=True)):
            role='target' if i<8 else 'teacher_gate'
            eid=f'balanced-opd:{DOMAINS[i][0]}:{r["family"]}'
            if any(r[k]!=twin[k] for k in ('question','reference_sql','mysql_schema')):
                raise ValueError('Paired fixture changed question semantics')
            for case,key in ((r,eid),(twin,eid+':counterfactual')):
                case.update(example_id=key, source='balanced_opd_synthetic',budget=BUDGETS[(i+j)%4],
                            purpose=role,rl_eligible=False,verifier_split='train',
                            schema_fingerprint=hashlib.sha256(normalize(case['mysql_schema']).encode()).hexdigest())
            text=user_messages(r,r['budget'])
            r['prompt_ids']=prompt_ids(encoder,text)
            r['demo_ids']=prompt_ids(encoder,demo_teacher_prompt(r,text))
            # Show the verified query and its intended plan without changing the student input.
            trusted = {'projection':'select exactly the requested columns and keep the specified order',
                       'simple_filter':'apply the requested status and count rows',
                       'date_status':'use both date bounds, then apply status',
                       'combined_filters':'all conditions apply together before the sum',
                       'distinct_join':'join on the ID and count distinct people',
                       'join_aggregation':'join on the ID and filter before summing',
                       'grouping':'filter records first and aggregate once per requested group',
                       'join_grouping':'join by ID, filter status, and group by district',
                       'top_n':'apply the status filter, ordering, and tie breaker before the limit',
                       'anti_join':'use a correlated exclusion and keep every eligible parent',
                       'having':'count per status and apply the threshold after aggregation',
                       'null_filter':'use IS NULL together with the status filter'}[r['family']]
            content=text[0]['content']
            front,end=content.rsplit('\n\nQuestion:\n',1)
            context=f'{front}\n\nVerified SQL plan: {trusted}.\n{r["reference_sql"]}\n\nQuestion:\n{end}'
            r['plan_ids']=prompt_ids(encoder,[dict(role='user',content=context)])
            r['repair_ids']=verified_assistant_context(r,encoder,scoped=False)
            r['scoped_repair_ids']=verified_assistant_context(r,encoder,scoped=True)
            synthetic.append(r)
            twins.append(twin)
    protected=train+held+staged
    overlap=lexical_overlaps(synthetic+screened['rows'],protected)
    if any(row['example_id'] in overlap for row in synthetic):
        raise ValueError('A synthetic question is too close to an RL question')
    screened_clean=[r for r in screened['rows'] if r['example_id'] not in overlap]
    anchors=unique_replay(screened_clean,96,rng)
    retention=[dict(r,purpose='retention') for r in screened_clean if r['purpose']=='teacher_gate']
    if len(retention)!=32:
        raise ValueError('Retention pool is too small after overlap checks')
    for row in anchors+retention:
        row['anchor_ids']=row['prompt_ids']
        for key in ('teacher_ids','short_teacher_ids','demo_teacher_ids'):
            row.pop(key,None)
    rows=synthetic+anchors+retention
    audit(rows,protected,encoder)
    if len({r['example_id'] for r in rows})!=len(rows):
        raise ValueError('Pool roles overlap')
    evaluation=[r for r in screened['evaluation'] if r['panel']=='hard_shop_train']
    for source,count in (('shop_sql',24),('unused_filtered_gretel',40)):
        all_questions=[r['example_id'] for r in held if r['source']==source]
        chosen=set(rng.sample(all_questions,count))
        evaluation.extend(dict(r,split='validation',panel='heldout_'+source)
                          for r in plan['held'] if r['example'] in chosen)
    for row in evaluation:
        row['seed']+=171061
    payload=dict(rows=rows,counterfactuals=twins,evaluation=evaluation,
                 rl_digest=plan['digest'],verifier_digest=plan['first_digest'])
    out.mkdir(parents=True,exist_ok=True)
    (out/'near-duplicate-audit.json').write_text(json.dumps(
        dict(checked_protected=len(protected), from_reserve_quarantined=overlap, selected_overlap_count=0),
        indent=2)+'\n')
    (out/'experiment.json').write_text(json.dumps(payload,sort_keys=True)+'\n')
    (out/'distill-only-denylist.jsonl').write_text(''.join(json.dumps(protected_key(r))+'\n' for r in rows))
    print('Pool:',Counter(r['purpose'] for r in rows),'counterfactuals:',len(twins),
          'evaluation:',Counter(r['panel'] for r in evaluation))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reserve', type=Path, required=True, help='Screened reserve experiment JSON')
    parser.add_argument('--frozen', type=Path, required=True, help='Folder with frozen train and validation JSONL')
    parser.add_argument('--staged-shop', type=Path, required=True, help='Protected staged Shop SQL JSONL')
    parser.add_argument('--tokenizer-file', type=Path, required=True, help='Original SFT-1 tokenizer JSON')
    parser.add_argument('--output', type=Path, required=True, help='Output folder for the audited payload')
    args = parser.parse_args()
    build(args.reserve, args.frozen, args.staged_shop, args.tokenizer_file, args.output)


if __name__ == '__main__':
    main()
