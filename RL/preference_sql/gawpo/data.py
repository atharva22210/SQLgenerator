"""Native-MySQL practice families for the underrepresented decisions."""

from collections import Counter, defaultdict
from datetime import date, timedelta
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from RL.balanced_opd.build import fixture_insert
from RL.balanced_opd.dataset import Encoder, jsonl, prompt_ids, user_messages
from RL.full_cycle.plan import BUDGETS,cycle_plan
from RL.preference_sql.build import audit_pairs,official_rows
from RL.preference_sql.contrast.build import check_families,filter_conflicts
from RL.preference_sql.localized.scale.build import anchor
from .settings import ARTIFACTS, LOCAL

PAYLOAD = LOCAL/'candidates.json.gz'
NOUNS = {
    'gretel_style': ('course enrollments','shipment logs','water samples','meter inspections',
                     'grant awards','lab orders','library loans','clinic visits','field reports','service tickets',
                     'research purchases','studio rentals','supplier invoices','project tasks','bus trips','storage transfers'),
    'shop_style': ('lamp orders','plant returns','shoe sales','paper shipments','toy rentals','ceramic orders',
                   'tent purchases','journal sales','camera returns','candle subscriptions','tool repairs','bookings',
                   'wholesale packs','account credits','gift exchanges','shelf deliveries')}
DOMAINS = ('metro','harbor','valley','inland','riverside','campus','uptown','market',
           'garden','coastal','industrial','central','suburban','regional','south','north')
SKILLS = ('table_selection','column_selection','join_keys','aggregation','arithmetic','subqueries',
          'predicate_values','comparison_logic')
FRAMES = ('Give {result} for {domain}.', 'For {domain}, report {result}.',
          'A report for {domain} needs {result}. Provide that result.',
          'Calculate {result} using the {domain} records.',
          'Summarize {domain} by returning {result}.',
          'What is {result} in {domain}?')


def emit_task_variants(skill, names, rows, secondary, accounts, start, variant):
    """Yield English result descriptions, SQL, and expected tuples from Python."""
    a,b,k1,k2,price,quantity,date1,date2,state,zone = names
    domain = a.replace('_',' ')
    closed = 'paid' if variant%2 else 'closed'
    region = 'west' if variant%2 else 'coastal'
    threshold = 15 + variant%4
    pred = lambda row:row[5]==closed
    score = lambda row:row[1]
    number = lambda x:[(x,)]
    for i,(purpose,sql,result) in enumerate(_describe(skill,a,b,k1,k2,price,quantity,date1,date2,state,zone,
                                                    rows,secondary,accounts,start,closed,region,threshold,pred,score,number,variant)):
        frame=FRAMES[(variant+i)%len(FRAMES)]
        yield frame.format(result=purpose,domain=domain),sql,result


def _describe(skill,a,b,key,other_key,p,q,opened,closed_on,status,zone,
              rows,secondary,accounts,start,closed,region,threshold,positive,score,number,variant):
    if skill=='table_selection':
        word = 'current intake' if variant%2 else 'live activity'
        name = 'archived intake' if variant%2 else 'archived activity'
        for table,data,caption in ((a,rows,word),(b,secondary,name)):
            yield f'the {p} sum for {caption} in the {table} table',f'SELECT SUM({p}) FROM {table}',number(sum(r[1] for r in data))
            yield f'the number of {caption} records in the {table} table',f'SELECT COUNT(*) FROM {table}',number(len(data))
    elif skill=='column_selection':
        lower=start.isoformat();upper=(start+timedelta(days=3)).isoformat()
        for field,index,meaning in ((opened,3,'opened or purchased'),(closed_on,4,'completed or fulfilled')):
            yield f'the count of rows {meaning} from {lower} to {upper} inclusive', (
                f"SELECT COUNT(*) FROM {a} WHERE {field} >= '{lower}' AND {field} <= '{upper}'"
            ),number(sum(lower<=r[index]<=upper for r in rows))
        for field,index in ((p,1),(q,2)):
            yield f'the sum of {field} for {closed} items',f"SELECT SUM({field}) FROM {a} WHERE {status} = '{closed}'",number(sum(r[index] for r in rows if positive(r)))
    elif skill=='join_keys':
        for foreign,idx,label in ((key,7,'primary'),(other_key,8,'secondary')):
            for left in (False,True):
                counts = [(i, sum(r[idx]==i for r in rows)) for i,_ in accounts]
                join='LEFT JOIN' if left else 'JOIN'
                yield f'the account code and count of matching {label} links for {"all accounts, including zero matches" if left else "accounts with matches"}',(
                    f'SELECT t.account_code, COUNT(e.event_id) FROM {b} AS t {join} {a} AS e '
                    f'ON t.account_code = e.{foreign} GROUP BY t.account_code'
                ),[r for r in counts if left or r[1]>0]
    elif skill=='aggregation':
        for agg,apply,desc in (('SUM',sum,'total'),('MIN',min,'minimum'),('MAX',max,'maximum'),
                               ('COUNT',len,'count')):
            selected=[r[1] for r in rows if positive(r)]
            expression=f'{agg}({p if agg!="COUNT" else "*"})'
            yield f'the {desc} {"of records" if agg=="COUNT" else "of "+p} for {closed} rows',f"SELECT {expression} FROM {a} WHERE {status} = '{closed}'",number(apply(selected))
    elif skill=='arithmetic':
        for symbol,operation,desc in (('*',lambda x,y:x*y,'multiplied by'),('-',lambda x,y:x-y,'minus'),
                                      ('+',lambda x,y:x+y,'plus')):
            for use_total in (True,False):
                if use_total!=(variant%2==0):continue
                text=f'the sum across rows of {p} {desc} {q}' if use_total else f'one {p} {desc} {q} value for each record'
                expr = f'{p} {symbol} {q}'
                values = [operation(r[1],r[2]) for r in rows]
                yield text,f'SELECT {f"SUM({expr})" if use_total else expr} FROM {a}',number(sum(values)) if use_total else [(x,) for x in values]
    elif skill=='subqueries':
        avg=sum(r[1] for r in rows)/len(rows)
        maximum=max(r[1] for r in rows)
        for op,func,test,caption in (('>','AVG',lambda r:r[1]>avg,'above the mean'),
                                     ('<','AVG',lambda r:r[1]<avg,'below the mean'),
                                     ('=','MAX',lambda r:r[1]==maximum,'equal to the maximum')):
            yield f'the event IDs with {p} {caption} across the entire table',f'SELECT event_id FROM {a} WHERE {p} {op} (SELECT {func}({p}) FROM {a})',[(r[0],) for r in rows if test(r)]
        linked={r[7] for r in rows}
        yield 'the codes of accounts without any primary links',(
            f'SELECT t.account_code FROM {b} AS t WHERE NOT EXISTS '
            f'(SELECT 1 FROM {a} AS e WHERE e.{key} = t.account_code)'
        ),[(i,) for i,_ in accounts if i not in linked]
    elif skill=='predicate_values':
        other = 'pending' if closed=='paid' else 'open'
        foil = 'east' if region=='west' else 'inland'
        for column,index,values in ((status,5,(closed,other)),(zone,6,(region,foil))):
            for value in values:
                yield f'the total {p} restricted to {column} equal to {value}',(
                    f"SELECT SUM({p}) FROM {a} WHERE {column} = '{value}'"
                ),number(sum(r[1] for r in rows if r[index]==value))
    elif skill=='comparison_logic':
        for op,test,caption in (('>=',lambda x:x>=threshold,'at least'),('>',lambda x:x>threshold,'greater than'),
                                ('<=',lambda x:x<=threshold,'at most'),('<',lambda x:x<threshold,'less than')):
            yield f'the number of rows where {p} is {caption} {threshold}',(
                f'SELECT COUNT(*) FROM {a} WHERE {p} {op} {threshold}'
            ),number(sum(test(score(r)) for r in rows))
        for connective in ('AND','OR'):
            chosen=[r for r in rows if r[1]>threshold and positive(r)] if connective=='AND' else [r for r in rows if r[1]>threshold or positive(r)]
            text=f'both {p} greater than {threshold} and {status} {closed}' if connective=='AND' else f'either {p} greater than {threshold} or {status} {closed}, including both'
            yield f'the sum of {q} for rows meeting {text}',(
                f"SELECT SUM({q}) FROM {a} WHERE {p} > {threshold} {connective} {status} = '{closed}'"
            ),number(sum(r[2] for r in chosen))


def family(style,skill,variant):
    """Use the same question and schema on two independently populated fixtures."""
    slot = SKILLS.index(skill)
    domain = NOUNS[style][(variant+slot*3)%len(NOUNS[style])].replace(' ','_')
    stem = f"{DOMAINS[(variant//4+slot)%len(DOMAINS)]}_{('early','late','north','south')[variant%4]}_{domain}"
    # The short semantic suffixes also keep native MySQL identifiers under 64 characters.
    a=f'{stem}_{("live","active","events","records")[slot%4]}'
    b=f'{stem}_'+('archive' if skill=='table_selection' else 'accounts')
    price,quantity,opened,closed_on,status,zone,key,other_key = (
        ('amount','units','opened_on','closed_on','state','area','primary_account','secondary_account'),
        ('charge','items','ordered_on','shipped_on','status','region','customer_id','bill_to_id'),
        ('value','quantity','created_on','finished_on','phase','district','owner_code','partner_code'),
        ('unit_price','item_count','received_on','cleared_on','stage','sector','member_id','payer_id'),
    )[(variant+slot)%4]
    # Vary schema size as well as field names. Columns unnecessary for the task
    # can be absent rather than added as repetitive distractors.
    column_spec=[('event_id','INT PRIMARY KEY',0),(price,'INT NOT NULL',1),(quantity,'INT NOT NULL',2)]
    if skill in ('column_selection','predicate_values','comparison_logic','aggregation'):
        column_spec.extend(((status,'VARCHAR(15)',5),(zone,'VARCHAR(15)',6)))
    if skill=='column_selection' or variant%5==0:
        column_spec.extend(((opened,'DATE',3),(closed_on,'DATE',4)))
    if skill in ('join_keys','subqueries'):
        column_spec.extend(((key,'INT',7),(other_key,'INT',8)))
    ddl_one=' ('+', '.join(f'{n} {t}' for n,t,_ in column_spec)+');'
    schema=f'CREATE TABLE {a}{ddl_one}'
    if skill=='table_selection':
        schema+=f'\nCREATE TABLE {b}{ddl_one}'
    if skill in ('join_keys','subqueries'):
        schema+=f'\nCREATE TABLE {b} (account_code INT PRIMARY KEY, label VARCHAR(16));'
    start=date(2028+variant%7,1+variant%12,8+variant%8)
    threshold=15+variant%4
    sets=[]
    for twin in (0,1):
        rng=Random(118401 + 1129*slot + 83*variant + 17*twin + int(style=='shop_style')*3)
        count=11+twin
        values=[threshold+off for off in (-9,-4,-1,0,1,2,3,5,7,8,12,15)]
        rng.shuffle(values)
        status_values=('pending','paid') if variant%2 else ('open','closed')
        areas=('west','east','north') if variant%2 else ('coastal','inland','metro')
        defmake=[]
        for i in range(1,count+1):
            defmake.append((i,values[i-1],2+(i*3+variant+twin)%9,
                            (start+timedelta(days=i%9-2)).isoformat(),
                            (start+timedelta(days=i%10-4)).isoformat(),
                            status_values[(i+twin+i//3)%3!=0],areas[(i+twin)%3],
                            (1,1,2,2,3,3,3,4,4,4,4,1)[i-1],
                            (2,3,3,3,3,3,4,4,4,4,4,2)[i-1]))
        data=defmake
        secondary=[(r[0],r[1]+3,*r[2:]) for r in data[:5+twin]]
        accounts=[(i,f'account {i}') for i in range(1,7)]
        def populate(table,rs):
            return fixture_insert(table,[tuple(r[i] for _,_,i in column_spec) for r in rs])
        inserts=[populate(a,data)]
        if skill=='table_selection':
            inserts.append(populate(b,secondary))
        if skill in ('join_keys','subqueries'):
            inserts.append(fixture_insert(b,accounts))
        spec=(a,b,key,other_key,price,quantity,opened,closed_on,status,zone)
        sets.append((inserts,list(emit_task_variants(skill,spec,data,secondary,accounts,start,variant))))
    family_id=f'gawpo:{style}:{skill}:{variant}'
    common=dict(family_id=family_id,fixture=family_id,database_id=family_id,domain=a,style=style,
                family=skill,bucket='contrast',split='train',verifier_split='train',mysql_schema=schema,
                rl_eligible=False)
    for index,(left,right) in enumerate(zip(sets[0][1],sets[1][1],strict=True)):
        if left[:2]!=right[:2]:
            raise ValueError('A fixture twin changed the question or expected SQL')
        eid=f'{family_id}:{index}'
        result=[dict(common,example_id=eid+suffix,question=r[0],reference_sql=r[1],expected=r[2],fixture_inserts=pack[0])
                for suffix,r,pack in zip(('',':alt'),(left,right),sets,strict=True)]
        result[1]['example_alt']=True
        yield result


def build():
    """Freeze an expanded candidate release after disjointness and oracle checks."""
    old=Path('/private/tmp/sqlgen-localized-dpo-1000/candidates.json')
    old_bundle=json.loads(old.read_text())
    frozen=Path('/private/tmp/sqlgen-final-business')
    train,held=[jsonl(frozen/'results'/'frozen'/(split+'.jsonl')) for split in ('train','validation')]
    original=json.loads(Path('/private/tmp/sqlgen-contrast-rpo/candidates.json').read_text())
    official=list(official_rows([frozen/'shop-official-validation.jsonl',frozen/'shop-official-test.jsonl']))
    protected=train+held+official+[r for r in original['rows'] if r['split']=='development']
    encoder=Encoder('/private/tmp/sqlgen-sft1-probe-tokenizer.json')
    groups=[]
    excluded=Counter()
    for style in NOUNS:
        for skill in SKILLS:
            for v in range(128):
                group=list(family(style,skill,v))
                try:
                    check_families([row for pair in group for row in pair])
                except ValueError:
                    excluded[skill]+=1
                    continue
                groups.extend(group)

    pairs,clashes=filter_conflicts(groups,protected)
    refs=defaultdict(list)
    for row,_ in pairs:refs[row['family_id']].append(row['reference_sql'])
    rows,twins,prompts=[list(old_bundle[key]) for key in ('rows','alternates','prompts')]
    tokens=Counter()
    for row,twin in pairs:
        k,j=map(int,row['example_id'].split(':')[-2:])
        budget=BUDGETS[(k+j)%4]
        ids=prompt_ids(encoder,user_messages(row,budget))
        row.update(prompt_ids=ids,schema_fingerprint=sha256(row['mysql_schema'].encode()).hexdigest())
        prompts.append(dict(example=row['example_id'],budget=budget,source=row['style'],
                            seed=191921+len(rows),ids=ids,wave=0,sql_anchor=anchor(
                                row['reference_sql'],refs[row['family_id']],encoder.tokenizer)))
        rows.append(row)
        twins.append(twin)
        tokens[row['family']]+=1
    audit=audit_pairs(rows,protected,encoder)
    train_ids={p['example']:p for p in prompts}
    if set(train_ids)!={r['example_id'] for r in rows}:
        raise ValueError('Repeating a training question cannot fill a quota')
    for p in prompts:p['wave']=0
    counts=Counter(r['family'] for r in rows)
    audit.update(candidate_questions=len(rows),candidate_families=dict(sorted(counts.items())),
                 new_families=dict(tokens),dropped_oracle_families=dict(excluded),overlap_families=clashes,
                 frozen_rl_digest=cycle_plan(train,held)['digest'])
    LOCAL.mkdir(parents=True,exist_ok=True)
    payload=dict(rows=rows,alternates=twins,prompts=prompts,audit=audit,
                 validation_sha=old_bundle['validation_sha'])
    PAYLOAD.write_bytes(gzip.compress(json.dumps(payload,separators=(',',':')).encode(),mtime=0))
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    (ARTIFACTS/'candidate-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('GAW_CANDIDATES',json.dumps(audit),flush=True)


if __name__=='__main__':
    build()
