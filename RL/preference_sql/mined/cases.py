"""Author disjoint tasks and Python oracles before sampling the model."""
from collections import defaultdict
from datetime import date, timedelta
from random import Random
from decimal import Decimal, ROUND_HALF_UP

from RL.balanced_opd.build import fixture_insert

BUSINESS = ('sawmill runs','drain audits','glass batches','quilt lots','weather readings',
            'harbor dredging','cable pulls','climbing checks','mill tests','recycling rounds',
            'tram checks','lease surveys','piano services','reed tests','pond inspections',
            'rail surveys','conduit checks','awning works','clock repairs','meteor scans')
COMMERCE = ('rug hires','compass sales','tent loans','saddle returns','poster shipments',
            'violin repairs','belt consignments','camera rentals','basket orders','stove services',
            'anchor deliveries','paddle loans','screen repairs','lens sales','mat dispatches',
            'raft shipments','drum rentals','gown fittings','tile orders','globe sales')
CATEGORIES = ('bronze','crimson','silver')
ZONES = ('inland','upland','coastal')
STATES = ('open','closed','void')
CHANNELS = ('mail','counter','portal')


def iso(value):
    return value.isoformat()


def calendar(index):
    """Cycle among different closed period definitions and concrete anchors."""
    year=2027+index%3
    variants=[(date(year,2,16),date(year,1,1),date(year,2,1),'the previous calendar month'),
              (date(year,10,9),date(year,7,1),date(year,10,1),'the previous completed calendar quarter'),
              (date(year,5,18),date(year-1,1,1),date(year,1,1),'the previous calendar year'),
              (date(year,4,22),date(year,4,1),date(year,5,1),'the calendar month containing the anchor date')]
    return variants[index%len(variants)]


def population(index,variant,commerce):
    """Return nonempty heterogeneous fixtures, including duplicate links and date boundaries."""
    rng=Random(190311+1949*index+17*variant+84350*commerce)
    _,lo,hi,_=calendar(index)
    actors=[(i,ZONES[i%3],('basic','plus')[(i//3)%2]) for i in range(1,25)]
    depots=[(1,'north'),(2,'south'),(3,'west')]
    rows=[]
    for i in range(1,91):
        day=lo+timedelta(days=rng.randrange(-21,(hi-lo).days+21))
        units=rng.randrange(1,25)
        rows.append((i,CATEGORIES[i%3],ZONES[(i//3)%3],units,2*units+rng.randrange(1,14),iso(day),
                     STATES[(i//9)%3],CHANNELS[(i//4)%3],rng.randrange(1,20),(i//3)%3+1))
    for d in (lo-timedelta(days=1),lo,hi-timedelta(days=1),hi):
        rows.append((len(rows)+1,'bronze','coastal',11,35,iso(d),'closed','counter',3,2))
    rng.shuffle(rows)
    return rows,actors,depots


def tasks(label,index,variant,commerce):
    name=label.replace(' ','_')
    rows,actors,depots=population(index,variant,commerce)
    group=defaultdict(list)
    for r in rows:
        group[r[1]].append(r[3])
    start,lo,hi,period=calendar(index)
    # Rotate the visible names and schema count. No names derive from frozen tasks.
    key,category,zone,units,amount,day,state,method=(
        ('entry_no','grade','site','pieces','charge','logged_on','phase','intake') if index%2 else
        ('record_no','class_code','area','unit_total','gross_value','recorded_on','stage','channel_code'))
    singular=label[:-1] if label.endswith('s') else label
    schemas={}
    names=[key,category,zone,units,amount,day,state,method,'account_key','depot_key']
    types=['INT','VARCHAR(18)','VARCHAR(18)','INT','INT','DATE','VARCHAR(12)','VARCHAR(12)','INT','INT']
    c='bronze' if index%2==0 else 'silver'
    z='inland' if index%3==0 else 'coastal'
    easy=[r for r in rows if r[1]==c]
    scoped=[r for r in easy if r[2]==z]
    zone_rows=[r for r in rows if r[2]==z]
    select=lambda body:f'{body} FROM {name}'
    q=lambda family,text,sql,expected,columns,scopes=(): (family,text,sql,expected,columns,scopes)
    count=lambda n:[(n,)]
    tasks=[
        q('unfiltered',f'How many {label} are recorded in total?',select('SELECT COUNT(*)'),count(len(rows)),[key]),
        q('unfiltered',f'What is the smallest {units} value across all {label}?',select(f'SELECT MIN({units})'),count(min(r[3] for r in rows)),[units,category]),
        q('unfiltered_metric',f'Find the highest {amount} over the full {label} ledger.',select(f'SELECT MAX({amount})'),count(max(r[4] for r in rows)),[amount,day,category]),
        q('single_filter',f'Count the {label} in the {c} {category}.',select('SELECT COUNT(*)')+f" WHERE {category} = '{c}'",count(len(easy)),[key,category,zone]),
        q('single_filter',f'How many {label} are listed for the {z} {zone}?',select('SELECT COUNT(*)')+f" WHERE {zone} = '{z}'",count(len(zone_rows)),[key,zone,category]),
        q('projection',f'Give the {amount} for {singular} {key} 17.',select(f'SELECT {amount}')+f' WHERE {key} = 17',
          count(next(r[4] for r in rows if r[0]==17)),[key,amount,units]),
        q('filter_coverage',f'For {label} in the {c} {category} at {z}, how many matching entries are there?',select('SELECT COUNT(*)')+
          f" WHERE {category} = '{c}' AND {zone} = '{z}'",count(len(scoped)),[key,category,zone,state]),
        q('threshold',f'In {z}, how many {label} have {units} of at least 11?',select('SELECT COUNT(*)')+f" WHERE {zone} = '{z}' AND {units} >= 11",
          count(sum(r[3]>=11 for r in zone_rows)),[key,zone,units,amount]),
        q('metric',f'What is the average {units} for {c} {label}, rounded to two decimal places?',select(f'SELECT ROUND(AVG({units}), 2)')+f" WHERE {category} = '{c}'",
          count(float((Decimal(sum(r[3] for r in easy))/Decimal(len(easy))).quantize(Decimal(".01"),rounding=ROUND_HALF_UP))),[key,units,amount,category]),
        q('grouping',f'Report the total {units} for each {category} of {label}.',select(f'SELECT {category}, SUM({units})')+f' GROUP BY {category}',
          sorted((k,sum(v)) for k,v in group.items()),[category,units,zone,amount]),
        q('no_grouping',f'Sum {units} across all {label} marked closed, as one total.',select(f'SELECT SUM({units})')+f" WHERE {state} = 'closed'",
          count(sum(r[3] for r in rows if r[6]=='closed')),[key,units,state,category]),
        q('date_restraint',f'When was the latest {c} {singular} recorded, across all dates?',select(f'SELECT MAX({day})')+f" WHERE {category} = '{c}'",
          count(max(r[5] for r in easy)),[day,category,state]),
        q('date_window',f'Using {iso(start)} as the anchor date, how many closed {label} fall in {period}?',select('SELECT COUNT(*)')+
          f" WHERE {day} >= '{iso(lo)}' AND {day} < '{iso(hi)}' AND {state} = 'closed'",
          count(sum(lo<=date.fromisoformat(r[5])<hi and r[6]=='closed' for r in rows)),[day,state,key]),
    ]
    if index%2==0:
        tasks.append(q('distinct_projection',f'Which distinct {category} values occur among closed {label}?',
            select(f'SELECT DISTINCT {category}')+f" WHERE {state} = 'closed'",
            sorted({(r[1],) for r in rows if r[6]=='closed'}),[category,state,amount]))
    else:
        tasks.append(q('literal_or',f'Count the {label} in either the bronze or crimson {category}.',
            select('SELECT COUNT(*)')+f" WHERE {category} IN ('bronze', 'crimson')",
            count(sum(r[1] in ('bronze','crimson') for r in rows)),[category,zone,key]))
    if index%3==0:
        tasks.append(q('having',f'For {label}, show {category} and row count for groups with at least 20 entries.',
            select(f'SELECT {category}, COUNT(*)')+f' GROUP BY {category} HAVING COUNT(*) >= 20',
            sorted((k,len(v)) for k,v in group.items() if len(v)>=20),[category,key]))
    elif index%3==1:
        best=sorted(easy,key=lambda r:(-r[4],r[0]))[:3]
        tasks.append(q('ranking',f'For {c} {label}, return the charge column {amount} and {key} for the three highest charges. Sort high to low, with smaller IDs first on ties.',
            select(f'SELECT {amount}, {key}')+f" WHERE {category} = '{c}' ORDER BY {amount} DESC, {key} ASC LIMIT 3",
            [(r[4],r[0]) for r in best],[key,amount,category]))
    else:
        tasks.append(q('measure_formula',f'For each {label} row in {z}, multiply {units} by {amount}. Return the sum of these products.',
            select(f'SELECT SUM({units} * {amount})')+f" WHERE {zone} = '{z}'",
            count(sum(r[3]*r[4] for r in zone_rows)),[units,amount,zone]))
    if commerce:
        account=name+'_accounts'; depot=name+'_depots'
        own={r[0]:r for r in actors}
        local={r[0] for r in actors if r[1]==z}
        local_events=[r for r in rows if r[8] in local]
        join=f' FROM {name} AS e JOIN {account} AS a ON a.account_key = e.account_key'
        account_ddl=f'CREATE TABLE {account} (account_key INT, home_zone VARCHAR(18), tier VARCHAR(10));'
        depot_ddl=f'CREATE TABLE {depot} (depot_key INT, depot_region VARCHAR(12));'
        schemas[account]=(account_ddl,actors)
        schemas[depot]=(depot_ddl,depots)
        tasks.extend([
            q('join_needed',f'How many {label} belong to accounts based in {z}?','SELECT COUNT(*)'+join+f" WHERE a.home_zone = '{z}'",
              count(len(local_events)),[key,'account_key',zone],(account,)),
            q('entity_grain',f'How many distinct {z} accounts have at least one closed {singular}?',
              'SELECT COUNT(DISTINCT a.account_key)'+join+f" WHERE a.home_zone = '{z}' AND e.{state} = 'closed'",
              count(len({r[8] for r in local_events if r[6]=='closed'})),['account_key',state,key],(account,)),
            q('join_restraint',f'How many {label} show {z} as the event {zone}? Use the event location.',
              select('SELECT COUNT(*)')+f" WHERE {zone} = '{z}'",count(len(zone_rows)),['account_key',zone,key],(account,)),
            q('join_three',f'How many {label} came from plus-tier accounts and used depots in the south region?',
              'SELECT COUNT(*)'+join+f" JOIN {depot} AS d ON d.depot_key = e.depot_key WHERE a.tier = 'plus' AND d.depot_region = 'south'",
              count(sum(own[r[8]][2]=='plus' and r[9]==2 for r in rows)),['account_key','depot_key',key],(account,depot)),
        ])
        if index%2==0:
            absent=sorted(local-{r[8] for r in rows if r[6]=='closed'})
            # IDs above 19 are guaranteed never to be events. This makes the
            # no-match case meaningful under both independently seeded copies.
            tasks.append(q('existence',f'List account keys for accounts based in {z} with no closed {label}. Sort by account key.',
                f"SELECT a.account_key FROM {account} a WHERE a.home_zone = '{z}' AND NOT EXISTS (SELECT 1 FROM {name} e WHERE e.account_key = a.account_key AND e.{state} = 'closed') ORDER BY a.account_key",
                [(i,) for i in absent],['account_key',state],(account,)))
        else:
            by_home=defaultdict(int)
            for r in rows:
                if r[6]=='closed':
                    by_home[own[r[8]][1]]+=r[3]
            tasks.append(q('relational_grouping',f'Show each account home zone and sum of {units} on closed {label} for that zone.',
                f'SELECT a.home_zone, SUM(e.{units})'+join+f" WHERE e.{state} = 'closed' GROUP BY a.home_zone",
                sorted(by_home.items()),['account_key',units,state],(account,)))
    for j,(family,text,sql,expected,columns,extra) in enumerate(tasks):
        # Include a decoy attribute in some schemas and vary column ordering so
        # the field position or schema width does not encode the answer.
        columns=list(dict.fromkeys(columns+([method] if index%4==1 else [])))
        if index%3==1:
            columns=columns[1:]+columns[:1]
        indexed=[names.index(k) for k in columns]
        fields=', '.join(f'{names[i]} {types[i]}' for i in indexed)
        ddl=f'CREATE TABLE {name} ({fields});'
        fixture=[fixture_insert(name,[tuple(r[i] for i in indexed) for r in rows])]
        for t in extra:
            sql_ddl,data=schemas[t]
            ddl+='\n'+sql_ddl
            fixture.append(fixture_insert(t,data))
        yield j,dict(example_id=f'mined-sql:{name}:{j:02}',domain=name,style='shop_style' if commerce else 'gretel_style',
            family=family,split='development' if index>=16 else 'train',verifier_split='train',question=text,
            reference_sql=sql,expected=expected,mysql_schema=ddl,fixture_inserts=fixture,
            fixture='mined:'+name,database_id='mined:'+name,rl_eligible=False)


def build_cases():
    for commerce,domains in ((False,BUSINESS),(True,COMMERCE)):
        for index,label in enumerate(domains):
            for (j,a),(k,b) in zip(tasks(label,index,0,commerce),tasks(label,index,1,commerce),strict=True):
                if j!=k or any(a[x]!=b[x] for x in ('mysql_schema','reference_sql','question')):
                    raise ValueError('Alternate fixture changed task semantics')
                yield a,dict(b,example_id=b['example_id']+':alt'),(index+j)%4
