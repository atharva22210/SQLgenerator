"""Generate SQL preference probes with independent fixture answers.

Each task contrasts one SQL decision suggested by a measured error family.
Two populated fixtures use the same question and independently sampled values.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from random import Random

from RL.balanced_opd.build import fixture_insert


@dataclass(frozen=True)
class Business:
    table: str
    records: str
    category: str
    categories: tuple[str, str, str]
    region: str
    regions: tuple[str, str, str]
    quantity: str
    rate: str
    event_date: str


BUSINESSES = (
    Business('archive_moves', 'archive movements', 'material', ('film','paper','glass'), 'vault', ('amber','onyx','jade'), 'box_count','handling_fee','moved_on'),
    Business('choir_sessions', 'choir sessions', 'ensemble', ('treble','chamber','concert'), 'hall', ('cedar','birch','aspen'), 'singer_count','seat_charge','rehearsed_on'),
    Business('trail_surveys', 'trail surveys', 'surface', ('gravel','boardwalk','stone'), 'sector', ('ridge','delta','basin'), 'marker_count','survey_cost','surveyed_on'),
    Business('seed_trials', 'seed trials', 'cultivar', ('alyssum','cosmos','oxalis'), 'plot', ('slope','loam','ridge'), 'seedling_count','unit_cost','planted_on'),
    Business('loom_runs', 'loom runs', 'fiber', ('hemp','linen','silk'), 'studio', ('slate','copper','pearl'), 'meter_count','material_rate','woven_on'),
    Business('kiln_sessions', 'kiln sessions', 'glaze', ('ash','salt','celadon'), 'workshop', ('mesa','alder','brook'), 'piece_count','firing_fee','fired_on'),
    Business('ferry_loads', 'ferry loads', 'vehicle_class', ('van','bicycle','truck'), 'dock', ('tide','dune','reef'), 'vehicle_count','deck_fee','loaded_on'),
    Business('observatory_slots', 'observatory slots', 'instrument', ('camera','prism','scanner'), 'tower', ('dawn','dusk','nova'), 'exposure_count','time_charge','observed_on'),
    Business('conservation_batches', 'conservation batches', 'treatment', ('wax','steam','solvent'), 'lab', ('flint','quartz','agate'), 'piece_total','supply_fee','treated_on'),
    Business('orchard_rounds', 'orchard inspection rounds', 'tree_kind', ('quince','fig','plum'), 'block_code', ('grove','crest','field'), 'tree_total','visit_rate','inspected_on'),
    Business('festival_sets', 'festival sets', 'act_type', ('poetry','strings','dance'), 'stage_zone', ('court','verge','arch'), 'attendee_count','entry_fee','performed_on'),
    Business('printroom_runs', 'printroom runs', 'stock', ('vellum','canvas','cotton'), 'press_room', ('river','cliff','vale'), 'sheet_count','ink_charge','printed_on'),
)


@dataclass(frozen=True)
class Commerce:
    people: str
    events: str
    person: str
    events_label: str
    id_key: str
    place: str
    places: tuple[str, str, str]
    date_key: str
    amount: str
    units: str


COMMERCE = (
    Commerce('gear_members','kit_hires','gear members','kit hires','member_key','pickup_hub',('North Pier','Elm Gate','River Dock'),'reserved_on','rental_fee','kit_count'),
    Commerce('spice_clubs','blend_dispatches','spice clubs','blend dispatches','club_key','club_zone',('Stone Row','East Arch','Ivy Yard'),'packed_on','blend_charge','pouch_count'),
    Commerce('studio_accounts','press_shipments','studio accounts','press shipments','studio_key','studio_area',('Copper End','Lake Gate','Maple Row'),'sent_on','press_fee','bundle_count'),
    Commerce('orchid_patrons','orchid_pickups','orchid patrons','orchid pickups','patron_key','collection_point',('Moss Hall','South Walk','Reed Bay'),'collected_on','plant_charge','pot_count'),
    Commerce('book_collectors','folio_shipments','book collectors','folio shipments','collector_key','collector_quarter',('Mill End','Coast Road','Oak Yard'),'shipped_on','folio_fee','folio_count'),
    Commerce('bicycle_memberships','frame_reservations','bicycle members','frame reservations','rider_key','return_depot',('Canal Dock','Cedar Court','Hill Arch'),'booked_on','frame_charge','frame_count'),
    Commerce('instrument_clients','reed_deliveries','instrument clients','reed deliveries','client_key','service_area',('Vale Point','Ash West','Crown Close'),'released_on','reed_fee','case_count'),
    Commerce('ceramic_accounts','tile_collections','ceramic accounts','tile collections','account_key','collection_area',('Beech Bank','Grey Port','Glen Row'),'issued_on','tile_charge','crate_count'),
    Commerce('lantern_hire_members','lantern_contracts','lantern hire members','lantern contracts','hire_key','hire_stand',('Mist Yard','Peak Way','Yew Court'),'signed_on','lamp_fee','lamp_count'),
    Commerce('perfume_subscribers','scent_parcels','perfume subscribers','scent parcels','subscriber_key','parcel_zone',('West Quay','Teal Bay','Rook Hill'),'dispatched_on','scent_charge','vial_count'),
    Commerce('puppet_leases','stage_crates','puppet leaseholders','stage crates','lease_key','venue_district',('Willow Dock','Oval Ward','Swan Road'),'picked_on','stage_fee','crate_units'),
    Commerce('map_buyers','atlas_packs','map buyers','atlas packs','buyer_key','route_zone',('Alder Bay','White Hook','Beacon Row'),'sealed_on','atlas_charge','pack_units'),
)


@dataclass(frozen=True)
class Task:
    family: str
    question: str
    chosen: str
    rejected: str
    expected: list[tuple]
    reasoning: str
    scopes: tuple[str, ...]


def scalar(value):
    return [(value,)]


def sql_value(value):
    return "'" + value.replace("'", "''") + "'"


def business_tasks(profile, index, fixture):
    rng = Random(82011 + 100 * index + fixture)
    p = profile
    category=p.categories[index % 3]
    region=p.regions[(index//2) % 3]
    table=p.table
    lower=f'{2027+index//4}-{index%4+2:02d}-11'
    upper=f'{2027+index//4}-{index%4+2:02d}-18'
    anchor=date.fromisoformat(lower)
    rows=[]
    for i in range(1,145):
        # Crossing category/region values ensures one predicate cannot stand in
        # for another. Out-of-window rows distinguish both temporal bounds.
        rows.append((i,p.categories[i%3],p.regions[(i//3)%3],rng.randrange(2,30),
                     rng.randrange(3,41),(anchor+timedelta(days=rng.randrange(-9,18))).isoformat(),int(i%5==0)))
    for day in (lower,upper):
        rows.append((len(rows)+1,category,region,13+index%4,7,day,0))
    rng.shuffle(rows)
    selected=[r for r in rows if r[1]==category and r[2]==region]
    reasons=(
        'Match both of the stated conditions before computing the requested result.',
        'Keep the wording of the comparison and the measured field in view.',
        'Determine the requested measure using the eligible records.',
        'Return the result at the level of detail the question specifies.',
        'Apply the threshold at the correct stage of the calculation.',
        'Use the requested fields and the specified output order.',
        'Use the complete calendar window and the other stated constraint.',
        'Interpret the requested criteria together and handle their overlap.',
    )
    c=f'{p.category} = {sql_value(category)}'
    z=f'{p.region} = {sql_value(region)}'
    cat=[r for r in rows if r[1]==category]
    zone=[r for r in rows if r[2]==region]
    def task(i,family,question,chosen,rejected,result):
        return Task(family,question,chosen,rejected,result,reasons[i],(table,))
    q1=(f'Across the {p.records}, total the {p.quantity.replace("_"," ")} for {category} in {region}. '
        f'Include only rows in that {p.region}.')
    # Mix the dropped side across databases so a fixed clause position cannot
    # classify the preference. Both resulting SQL statements remain valid.
    drop=c if index%2==0 else z
    yield task(0,'filter_coverage',q1,f'SELECT SUM({p.quantity}) FROM {table} WHERE {c} AND {z}',
               f'SELECT SUM({p.quantity}) FROM {table} WHERE {drop}',scalar(sum(r[3] for r in selected)))
    threshold=13+index%4
    comparison='at least' if index%2==0 else 'at most'
    op='>=' if index%2==0 else '<='
    wrong_op='>' if index%2==0 else '<'
    eligible=lambda n: n>=threshold if index%2==0 else n<=threshold
    yield task(1,'literal_or_bound',f'Within {region}, how many {p.records} recorded {comparison} {threshold} for {p.quantity.replace("_"," ")}?',
               f'SELECT COUNT(*) FROM {table} WHERE {z} AND {p.quantity} {op} {threshold}',
               f'SELECT COUNT(*) FROM {table} WHERE {z} AND {p.quantity} {wrong_op} {threshold}',
               scalar(sum(eligible(r[3]) for r in zone)))
    if index%3==0:
        metric=f'SUM({p.quantity} * {p.rate})'; wrong=f'SUM({p.rate})'
        ask=f'total charge, calculated by multiplying {p.quantity} by {p.rate} per row and summing'
        answer=sum(r[3]*r[4] for r in cat)
    elif index%3==1:
        metric=f'MAX({p.quantity})'; wrong=f'MIN({p.quantity})'
        ask=f'largest recorded {p.quantity.replace("_"," ")}'
        answer=max(r[3] for r in cat)
    else:
        metric=f'SUM({p.quantity})'; wrong='COUNT(*)'
        ask=f'sum of {p.quantity.replace("_"," ")}'
        answer=sum(r[3] for r in cat)
    yield task(2,'aggregate_metric',f'What is the {ask} for the {category} {p.records}?',
               f'SELECT {metric} FROM {table} WHERE {c}',f'SELECT {wrong} FROM {table} WHERE {c}',scalar(answer))
    group_metric='COUNT(*)' if index%2 else f'SUM({p.quantity})'
    group_text='row count' if index%2 else f'total {p.quantity.replace("_"," ")}'
    grain=Counter(r[2] for r in cat) if index%2 else defaultdict(int)
    if index%2==0:
        for r in cat:
            grain[r[2]]+=r[3]
    yield task(3,'grouping_grain',f'For {category} {p.records}, report one row per {p.region} with its {group_text}, sorted by {p.region}.',
               f'SELECT {p.region}, {group_metric} FROM {table} WHERE {c} GROUP BY {p.region} ORDER BY {p.region}',
               f'SELECT {p.region}, {group_metric} FROM {table} WHERE {c} GROUP BY {p.region}, {p.event_date} ORDER BY {p.region}',
               sorted(grain.items()))
    tally=Counter(r[1] for r in zone if r[6]==0)
    # Data-independent, user-stated threshold on the sum of the recorded units.
    sums=defaultdict(int)
    for r in zone:
        if not r[6]:
            sums[r[1]]+=r[3]
    cap=130
    base=f'SELECT {p.category}, COUNT(*) FROM {table} WHERE {z} AND correction = 0 GROUP BY {p.category}'
    if index%2==0:
        # A HAVING predicate distinguishes per-category totals from row counts.
        yield task(4,'having_threshold',f'For non-correction {p.records} in {region}, show each {p.category} and its row count only when its combined {p.quantity} exceeds {cap}. Sort by {p.category}.',
                   f'{base} HAVING SUM({p.quantity}) > {cap} ORDER BY {p.category}',
                   f'{base} HAVING COUNT(*) > {cap} ORDER BY {p.category}',
                   sorted((k,n) for k,n in tally.items() if sums[k]>cap))
    else:
        thresh=12
        yield task(4,'having_threshold',f'For non-correction {p.records} in {region}, show each {p.category} and its row count if there are at least {thresh} such rows. Sort by {p.category}.',
                   f'{base} HAVING COUNT(*) >= {thresh} ORDER BY {p.category}',
                   f'{base} HAVING COUNT(*) < {thresh} ORDER BY {p.category}',
                   sorted((k,n) for k,n in tally.items() if n>=thresh))
    # Both fields are present and plausible. This targets semantic grounding,
    # independent of whether a guessed name would reach MySQL execution.
    yield task(5,'column_grounding',f'For {p.records} in {region} marked as corrections, display each row ID and its {p.rate.replace("_"," ")}, in row ID order.',
               f'SELECT row_id, {p.rate} FROM {table} WHERE {z} AND correction = 1 ORDER BY row_id',
               f'SELECT row_id, {p.quantity} FROM {table} WHERE {z} AND correction = 1 ORDER BY row_id',
               sorted((r[0],r[4]) for r in zone if r[6]))
    chosen=f"SELECT COUNT(*) FROM {table} WHERE {c} AND {p.event_date} >= '{lower}' AND {p.event_date} < '{upper}'"
    mutant=f"SELECT COUNT(*) FROM {table} WHERE {c} AND {p.event_date} >= '{lower}'" if index%2 else chosen.replace(" < "," <= ")
    yield task(6,'date_window',f'Count the {category} {p.records} dated from {lower} up to but excluding {upper}.',
               chosen,mutant,scalar(sum(lower<=r[5]<upper for r in cat)))
    if index%2==0:
        yield task(7,'boolean_scope',f'For {p.records} that are either {category} or in {region}, count just the correction rows. Count each row once.',
                   f'SELECT COUNT(*) FROM {table} WHERE ({c} OR {z}) AND correction = 1',
                   f'SELECT COUNT(*) FROM {table} WHERE {c} OR {z} AND correction = 1',
                   scalar(sum((r[1]==category or r[2]==region) and r[6] for r in rows)))
    else:
        yield task(7,'rank_and_limit',f'Give the row ID and {p.quantity} of the three {category} {p.records} with the greatest {p.quantity}, highest first. Break ties by lowest row ID.',
                   f'SELECT row_id, {p.quantity} FROM {table} WHERE {c} ORDER BY {p.quantity} DESC, row_id LIMIT 3',
                   f'SELECT row_id, {p.quantity} FROM {table} WHERE {c} ORDER BY {p.rate} DESC, row_id LIMIT 3',
                   [(r[0],r[3]) for r in sorted(cat,key=lambda r:(-r[3],r[0]))[:3]])
    ddl=f'CREATE TABLE {table} (row_id INT, {p.category} VARCHAR(24), {p.region} VARCHAR(24), {p.quantity} INT, {p.rate} INT, {p.event_date} DATE, correction INT);'
    yield {table: (ddl,rows)}


def commerce_tasks(p, index, fixture):
    rng=Random(91204+100*index+fixture)
    location=p.places[index%3]
    place_literal=sql_value(location)
    event,person=p.events,p.people
    # Quarter is defined by the task's fixed business clock, not session time.
    year=2027+index//4
    start=date(year,4,1)
    end=date(year,7,1)
    as_of=date(year,7,17)
    people=[(i,p.places[i%3],('annual','seasonal')[i%2]) for i in range(1,46)]
    lookup={r[0]:r for r in people}
    eligible=[r[0] for r in people if r[1]==location and r[0]<=34]
    target=('fulfilled','voided','queued')[(index//2)%3]
    excluded=eligible[-1]
    events=[]
    for i in range(1,211):
        when=start+timedelta(days=rng.randrange(-16,110))
        # A decoy identifier stays within the same numeric range and often
        # refers to a real person. Joining it is executable but misattributes rows.
        parent=rng.randrange(1,35)
        alternate=parent%34+1
        state=('fulfilled','voided','queued')[i%3]
        if parent==excluded and state==target:
            state='queued' if target!='queued' else 'voided'
        method=('counter','portal','kiosk')[(i//3)%3]
        events.append((i,parent,alternate,when.isoformat(),state,method,
                       rng.randrange(7,150),rng.randrange(2,11),None if i%4==0 else f'code_{i%7}'))
    for d in (start-timedelta(days=1),start,end-timedelta(days=1),end):
        events.append((len(events)+1,eligible[0],eligible[1],d.isoformat(),'fulfilled','counter',20,3,None))
    alternate_state='voided' if target!='voided' else 'queued'
    events.append((len(events)+1,excluded,eligible[0],str(start),alternate_state,'counter',20,3,None))
    loc_people={r[0] for r in people if r[1]==location}
    actual=[r for r in events if r[4]==target and r[1] in loc_people]
    via_referrer=[r for r in events if r[4]==target and r[2] in loc_people]
    # Rarely the two incorrect populations tie by count or sum. A local
    # boundary row makes the fixture discriminate that exact join error.
    if len(actual)==len(via_referrer) or sum(r[6] for r in actual)==sum(r[6] for r in via_referrer):
        nonlocal_id=next(i for i in lookup if i not in loc_people)
        events.append((len(events)+1,eligible[0],nonlocal_id,str(start),target,'portal',113,5,None))
    rng.shuffle(events)
    loc_events=[r for r in events if r[1] in loc_people]
    first=f'e.{p.id_key} = p.{p.id_key}'
    join=f'FROM {event} e JOIN {person} p ON {first}'
    place=f'p.{p.place} = {place_literal}'
    physical=f'{p.amount}'.replace('_',' ')
    reasons=(
        'Identify the correct relationship before applying the requested location.',
        'Keep the count at the entity level requested by the question.',
        'Translate the supplied calendar anchor into a closed reporting window.',
        'Use both conditions when determining which records qualify.',
        'Find entries in the requested population that have no qualifying relationship.',
        'Distinguish the financial measure from the number of physical units.',
        'Check which field the qualifier describes before filtering.',
        'Keep the requested output grain and apply the stated constraint.',
    )
    def task(i,family,question,chosen,rejected,answer, scopes=(event,person)):
        return Task(family,question,chosen,rejected,answer,reasons[i],scopes)
    state=target
    state_clause=f"e.fulfillment = '{state}'"
    targeted=[r for r in loc_events if r[4]==state]
    if index%2==0:
        chosen=f'SELECT COUNT(*) {join} WHERE {place} AND {state_clause}'
        wrong=chosen.replace(f'e.{p.id_key} =','e.referred_by =',1)
        ask=f'How many {state} {p.events_label} belong to {p.person} based at {location}?'
        answer=scalar(len(targeted))
    else:
        chosen=f'SELECT SUM(e.{p.amount}) {join} WHERE {place} AND {state_clause}'
        wrong=chosen.replace(f'e.{p.id_key} =','e.referred_by =',1)
        ask=f'What is the combined {physical} for {state} {p.events_label} linked to the {p.person} at {location}?'
        answer=scalar(sum(r[6] for r in targeted))
    yield task(0,'join_key',ask,chosen,wrong,answer)
    chosen=f'SELECT COUNT(DISTINCT p.{p.id_key}) {join} WHERE {place} AND {state_clause}'
    yield task(1,'entity_count_grain',f'Count the different {p.person} at {location} with one or more {state} {p.events_label}.',
               chosen,chosen.replace(f'COUNT(DISTINCT p.{p.id_key})','COUNT(*)'),scalar(len({r[1] for r in targeted})))
    earlier=f"{p.date_key} >= '{start}'"
    later=f"{p.date_key} < '{end}'"
    base=f"SELECT COUNT(*) FROM {event} WHERE {earlier} AND {later} AND fulfillment = 'fulfilled'"
    error=(base.replace(later,f"{p.date_key} <= '{end}'") if index%2==0 else
           base.replace(f'{earlier} AND {later}',f"{p.date_key} >= '{end}'"))
    yield task(2,'date_anchor',f'As of {as_of}, how many fulfilled {p.events_label} were recorded in the previous completed calendar quarter?',
               base,error,scalar(sum(str(start)<=r[3]<str(end) and r[4]=='fulfilled' for r in events)),(event,))
    method=('counter','portal','kiosk')[index%3]
    channel=f"intake = '{method}'"
    base=f"SELECT SUM({p.units}) FROM {event} WHERE fulfillment = '{state}' AND {channel}"
    yield task(3,'filter_coverage',f'Restrict the {p.events_label} to the {method} intake and {state} status. What is the sum of {p.units.replace("_"," ")}?',
               base,base.replace(f' AND {channel}',''),scalar(sum(r[7] for r in events if r[5]==method and r[4]==state)),(event,))
    # Some members have no event, while others have events without the target
    # status. The wrong query changes the scope of the NOT EXISTS itself.
    sub=f'SELECT 1 FROM {event} e WHERE {first} AND {state_clause}'
    base=f'SELECT p.{p.id_key} FROM {person} p WHERE {place} AND NOT EXISTS ({sub}) ORDER BY p.{p.id_key}'
    wrong=base.replace(f' AND {state_clause}', '') if index%2==0 else base.replace('NOT EXISTS','EXISTS')
    yield task(4,'existence_scope',f'Return the IDs, smallest first, of {p.person} at {location} with no {state} {p.events_label}.',
               base,wrong,[(i,) for i in sorted(loc_people) if not any(r[1]==i and r[4]==state for r in events)])
    base=f"SELECT SUM({p.amount}) FROM {event} WHERE fulfillment = '{state}' AND promo_code IS NULL"
    yield task(5,'aggregate_metric',f'For {state} {p.events_label} with no promo code recorded, what is the total {physical}?',
               base,base.replace(f'SUM({p.amount})',f'SUM({p.units})'),
               scalar(sum(r[6] for r in events if r[4]==state and r[8] is None)),(event,))
    bound=8+index%2
    base=f"SELECT COUNT(*) FROM {event} WHERE intake = '{method}' AND {p.units} >= {bound}"
    yield task(6,'column_grounding',f'Among {p.events_label} entered through the {method}, how many have at least {bound} in {p.units}?',
               base,base.replace(f'{p.units} >=',f'{p.amount} >='),
               scalar(sum(r[5]==method and r[7]>=bound for r in events)),(event,))
    if index%2==0:
        base=f'SELECT p.{p.place}, SUM(e.{p.units}) {join} WHERE {state_clause} GROUP BY p.{p.place} ORDER BY p.{p.place}'
        summed=defaultdict(int)
        for r in events:
            if r[4]==state:
                summed[lookup[r[1]][1]]+=r[7]
        yield task(7,'grouping_grain',f'Give each {p.place} and its aggregate {p.units} for {state} {p.events_label}. Output one row per location in name order.',
                   base,base.replace(f'GROUP BY p.{p.place}',f'GROUP BY p.{p.place}, p.membership'),sorted(summed.items()))
    else:
        base=f"SELECT event_key, {p.amount} FROM {event} WHERE intake = '{method}' ORDER BY {p.amount} DESC, event_key LIMIT 4"
        rank=sorted((r for r in events if r[5]==method),key=lambda r:(-r[6],r[0]))[:4]
        yield task(7,'rank_and_limit',f'For {p.events_label} taken through the {method}, return the four largest {physical} amounts with event IDs. Sort largest first and use the smaller event ID to break ties.',
                   base,base.replace(f'{p.amount} DESC',f'{p.amount} ASC'),[(r[0],r[6]) for r in rank],(event,))
    people_schema=f'CREATE TABLE {person} ({p.id_key} INT, {p.place} VARCHAR(24), membership VARCHAR(12));'
    event_schema=(f'CREATE TABLE {event} (event_key INT, {p.id_key} INT, referred_by INT, {p.date_key} DATE, '
                  f'fulfillment VARCHAR(12), intake VARCHAR(12), {p.amount} INT, {p.units} INT, promo_code VARCHAR(12));')
    yield {event:(event_schema,events),person:(people_schema,people)}


def fixture_record(task, tables, key):
    """Bind one task to a scoped database containing every referenced table."""
    return dict(example_id=key,verifier_split='train',question=task.question,reference_sql=task.chosen,
                mutant=task.rejected,expected=task.expected,database_id='preference:'+','.join(task.scopes),
                mysql_schema='\n'.join(tables[name][0] for name in task.scopes),
                fixture_inserts=[fixture_insert(name,tables[name][1]) for name in task.scopes])


def build_cases():
    """Yield two native fixture records and a metadata record for every question."""
    for style,profiles,factory in (('gretel_style',BUSINESSES,business_tasks),('shop_style',COMMERCE,commerce_tasks)):
        for index,profile in enumerate(profiles):
            *main,main_tables=factory(profile,index,0)
            *twin,twin_tables=factory(profile,index,1)
            for j,(task,alt) in enumerate(zip(main,twin,strict=True)):
                if any(getattr(task,k)!=getattr(alt,k) for k in ('family','question','chosen','rejected','reasoning','scopes')):
                    raise ValueError('Alternate fixture changed task text or logic')
                key=f'sql-pref:{style}:{index:02}:{j:02}'
                yield (fixture_record(task,main_tables,key),fixture_record(alt,twin_tables,key+':alt'),
                       dict(style=style,domain=task.scopes[0],family=task.family,reasoning=task.reasoning,index=index,task_index=j))
