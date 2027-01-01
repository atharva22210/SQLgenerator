"""Find a decision where a genuine step-8 SQL prefix can be replayed exactly."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from sqlglot import exp
from sqlglot.errors import SqlglotError
from tokenizers import Tokenizer

from RL.full_cycle.plan import CAPS
from RL.preference_sql.contrast.pairing import SQL, query_ast
from RL.preference_sql.localized.pairs import (
    MYSQL, common_prefix, minimal_sql, preserve_text, token_key,
)
from RL.preference_sql.localized.report import key
from RL.preference_sql.localized.scale.report import baseline
from .settings import ARTIFACTS, LOCAL, SAMPLES


def sql_atoms(sql):
    """Lexical MySQL tokens distinguish full value and identifier decisions."""
    return MYSQL.tokenize(sql)


def describe_atom(atom):
    if atom is None:
        return None
    kind, text = token_key(atom)
    return [kind.name, text]


def token_span(encoded, low, high):
    """Map a lexical SQL atom to all overlapping model-token indices."""
    members = [i for i, (start, stop) in enumerate(encoded.offsets)
               if start<high and stop>low]
    return (members[0], members[-1]+1) if members else None


def candidate(tokenizer, panel, ref, draw, rank):
    """Stop before the first changed SQL atom, with no tokens borrowed from the reference.

    To qualify, the original completion must parse, both SQL strings must
    start with the same meaningful SQL before the edit, and the supplied
    model tokens must be an exact prefix of the original rejected answer.
    """
    ids = draw['ids']
    if len(ids)<3 or ids[-1]!=0 or not draw['parseable'] or draw['reward']!=0:
        return None
    if draw['reason']!='execution_result_mismatch':
        return None
    raw = tokenizer.decode(ids[:-1],skip_special_tokens=False)
    match = SQL.search(raw)
    if not match:
        return None
    old = match[1].strip()
    target = query_ast(ref['reference_sql'])
    edit = minimal_sql(old,ref['reference_sql'])
    if edit:
        repaired,component = edit
        kind = 'one_clause'
    else:
        repaired = preserve_text(old,target.sql(dialect='mysql'))
        if query_ast(repaired).sql(dialect='mysql',normalize=True)!=target.sql(dialect='mysql',normalize=True):
            return None
        component = None
        kind = 'first_of_multiple'
    a,b = [sql_atoms(sql) for sql in (old,repaired)]
    i = common_prefix(list(map(token_key,a)),list(map(token_key,b)))
    if i==len(a)==len(b):
        return None
    prior = a[:i]
    if not prior or prior[0].token_type.name!='SELECT':
        return None
    froms = [j for j,t in enumerate(prior) if t.token_type.name=='FROM']
    if not froms:
        # SELECT can itself contain the first wrong decision. Keep these
        # only when the paired queries use the same base tables.
        actual = query_ast(old)
        tables = lambda query: {node.name.casefold() for node in query.find_all(exp.Table)}
        if kind!='one_clause' or component not in ('expressions','distinct') or tables(actual)!=tables(target):
            return None
    elif froms[0]+1>=len(prior) or prior[froms[0]+1].token_type.name not in ('VAR','IDENTIFIER'):
        return None
    correct_atom = describe_atom(b[i]) if i<len(b) else None
    wrong_atom = describe_atom(a[i]) if i<len(a) else None
    # Optional alias syntax is not a semantic decision. Skip those pivots
    # even when the query has a genuine result-changing error later on.
    if any(atom and atom[0]=='ALIAS' for atom in (correct_atom,wrong_atom)):
        return None

    edge = match.start(1)+len(match[1])-len(match[1].lstrip())
    ending = match.start(1)+len(match[1].rstrip())
    newtext = raw[:edge]+repaired+raw[ending:]
    old_enc = tokenizer.encode(raw, add_special_tokens=False)
    new_enc = tokenizer.encode(newtext, add_special_tokens=False)
    if old_enc.ids!=ids[:-1]:
        return None

    def atom_bounds(atoms, statement, text, encoded):
        if i<len(atoms):
            atom = atoms[i]
            return token_span(encoded,edge+atom.start,edge+atom.end+1)
        end_marker = text.index('</sql>',edge+len(statement))
        return token_span(encoded,end_marker,end_marker+len('</sql>'))

    badpos = atom_bounds(a,old,raw,old_enc)
    goodpos = atom_bounds(b,repaired,newtext,new_enc)
    if not badpos or not goodpos:
        return None
    split = min(badpos[0],goodpos[0],common_prefix(old_enc.ids,new_enc.ids))
    # If BPE merges the boundary with a previous word, begin at the earlier
    # token. Tokens already written by step 8 stay byte-for-byte unchanged.
    prefix = ids[:split]
    good = new_enc.ids[split:goodpos[1]]
    bad = old_enc.ids[split:badpos[1]]
    if (len(prefix)<1 or not good or not bad or good==bad or
            len(new_enc.ids)+1>CAPS[panel['budget']]):
        return None
    prefix_text = tokenizer.decode(prefix,skip_special_tokens=False)
    stem = prefix_text[edge:]
    if not stem.strip() or edge >= len(prefix_text):
        return None
    return dict(example=panel['example'],budget=panel['budget'],prompt_ids=panel['ids'],
                seed=panel['seed'],prefix_ids=prefix,prefix_sql=stem,
                baseline_draw=rank,original_ids=ids,correct_ids=new_enc.ids+[0],
                chosen_decision=good,rejected_decision=bad,
                correct_fragment=tokenizer.decode(good,skip_special_tokens=False),
                wrong_fragment=tokenizer.decode(bad,skip_special_tokens=False),
                correct_atom=correct_atom,wrong_atom=wrong_atom,
                atom_index=i,correction_kind=kind,component=component,
                original_sql=old,correct_sql=repaired,question=ref['question'])


def priority(row):
    """Prefer an executable one-clause repair whose first change is substantive."""
    return (row['correction_kind']!='one_clause',
            len(row['chosen_decision'])+len(row['rejected_decision']),
            -len(row['prefix_sql']),row['budget'],row['baseline_draw'])


def select(options):
    """Offer three verified-path candidates per cohort and question for native screening."""
    result = []
    for items in options.values():
        seen = set()
        for row in sorted(items,key=priority):
            fingerprint = (row['budget'],tuple(row['prefix_ids']),tuple(row['chosen_decision']))
            if fingerprint not in seen:
                row['preflight_rank'] = len(seen)
                result.append(row)
                seen.add(fingerprint)
            if len(seen)==3:
                break
    return sorted(result,key=lambda r:(r['cohort'],r['example'],r['preflight_rank']))


def build():
    panel_path = Path('artifacts/rl/sql-mined-preference/balanced-validation/panel.json')
    held = json.loads(panel_path.read_text())['panel']
    selection = json.loads(Path('artifacts/rl/localized-dpo-1000/selection.json').read_text())
    baseline_rows = baseline(held,selection['development'])['heldout']['step8']
    ref_file = Path('/private/tmp/sqlgen-final-business/results/frozen/validation.jsonl')
    refs = {r['example_id']:r for r in map(json.loads,ref_file.read_text().splitlines())}
    tokenizer = Tokenizer.from_file('/private/tmp/sqlgen-sft1-probe-tokenizer.json')
    groups = []
    for prompt in held:
        if prompt['source']!='shop_sql':
            continue
        outcomes = [a['reward'] for a in baseline_rows[key(prompt)]['answers']]
        if len(outcomes)!=SAMPLES or any(value not in (0,1) for value in outcomes):
            continue
        wins = sum(outcomes)
        if wins<SAMPLES:
            groups.append((prompt,'unsolved' if wins==0 else 'mixed',wins))
    options = {}
    for item,cohort,wins in groups:
        eid = item['example']
        for rank,answer in enumerate(baseline_rows[key(item)]['answers']):
            try:
                row = candidate(tokenizer,item,refs[eid],answer,rank)
            except (ValueError,SqlglotError,AttributeError,RecursionError):
                continue
            if row:
                row.update(cohort=cohort, original_correct_rollouts=wins)
                options.setdefault((cohort,eid),[]).append(row)
    deck = select(options)
    cohorts = ('unsolved','mixed')
    audit = {cohort:dict(
        source_groups=sum(category==cohort for _,category,_ in groups),
        source_questions=len({p['example'] for p,category,_ in groups if category==cohort}),
        eligible_questions=sum(category==cohort for category,_ in options),
        candidate_prefixes=sum(len(items) for (category,_),items in options.items() if category==cohort),
        submitted_prefixes=sum(row['cohort']==cohort for row in deck),
        kinds=dict(Counter(row['correction_kind'] for row in deck if row['cohort']==cohort))
    ) for cohort in cohorts}
    source = Path('/private/tmp/sqlgen-opd-val1000.json')
    payload = dict(manifest_sha256=sha256(source.read_bytes()).hexdigest(),audit=audit,options=deck)
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    LOCAL.parent.mkdir(parents=True,exist_ok=True)
    LOCAL.write_text(json.dumps(payload,separators=(',',':'))+'\n')
    print(json.dumps(audit),flush=True)


if __name__=='__main__':
    build()
