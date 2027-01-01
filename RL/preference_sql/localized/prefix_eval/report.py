"""Report first-decision and complete-query outcomes for both prefix cohorts."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
from random import Random
from statistics import mean

import modal
from sqlglot.errors import SqlglotError
from tokenizers import Tokenizer

from RL.baseline_goldilocks.metrics import pass_at_k
from RL.preference_sql.localized.report import index, key
from RL.preference_sql.localized.scale.report import baseline
from .build import describe_atom, sql_atoms
from .settings import ARTIFACTS, MODELS, OUTPUT, SAMPLES

SQL_OPEN = re.compile(r'<sql>',re.I)
CLOSE = re.compile(r'</sql>',re.I)
ENDING = {'SEMICOLON', 'END'}


def fetch(remote, name):
    """Cache the immutable Modal output by model."""
    path = ARTIFACTS/f'{name}.json'
    if not path.exists():
        raw = b''.join(remote.read_file(str(OUTPUT.relative_to('/vol')/f'{name}.json')))
        json.loads(raw)
        path.write_bytes(raw)
    return json.loads(path.read_text())


def atom_at(decoder, row, suffix):
    """Read the intended lexical position even if a later SQL token is broken."""
    ids = row['prefix_ids']+suffix
    text = decoder.decode(ids[:-1] if ids[-1]==0 else ids,skip_special_tokens=False)
    opening = SQL_OPEN.search(text)
    if opening is None:
        return None
    body = text[opening.end():]
    closing = CLOSE.search(body)
    if closing:
        body = body[:closing.start()]
    position = row['atom_index']
    try:
        tokens = sql_atoms(body)
    except SqlglotError:
        # The full response may contain an unclosed literal long after the
        # diagnostic position. Only use a lexable head with a subsequent
        # complete token, so partial identifiers cannot count as exact hits.
        for match in list(re.finditer(r'\s+|[,;()]',body))[:100]:
            try:
                head = sql_atoms(body[:match.end()])
            except SqlglotError:
                continue
            if len(head)>position+1:
                return describe_atom(head[position])
        return None
    if len(tokens)>position:
        return describe_atom(tokens[position])
    if len(tokens)==position and closing:
        return ['END','']
    return None


def same_decision(actual, expected):
    """Allow quoted identifiers and either form of finishing a query."""
    if actual is None:
        return False
    if expected is None:
        return actual[0] in ENDING
    if expected[0] in ENDING:
        return actual[0] in ENDING
    if actual[0] in ('VAR','IDENTIFIER') and expected[0] in ('VAR','IDENTIFIER'):
        return actual[1]==expected[1]
    return actual==expected


def evidence(decoder, row, attempt):
    """Keep both lexical and actual execution judgments."""
    atom = atom_at(decoder,row,attempt['suffix_ids'])
    goal = row['chosen_decision']
    return dict(attempt,first_atom=atom,correct_decision=same_decision(atom,row['correct_atom']),
                original_wrong_decision=same_decision(atom,row['wrong_atom']),
                exact_decision_tokens=attempt['suffix_ids'][:len(goal)]==goal)


def decision_family(row):
    """Group diagnostic atoms by the operation being matched."""
    atom = row['correct_atom']
    kind = atom[0] if atom else 'END'
    if kind in ENDING:
        return 'stop_or_continue'
    if kind in ('VAR','IDENTIFIER','STRING','NUMBER'):
        return 'identifier_expression_or_value'
    if kind in ('EQ','NEQ','GT','GTE','LT','LTE','BETWEEN','IS'):
        return 'comparison_operator'
    return 'clause_keyword'


def by_decision_family(panel, models):
    output = {}
    for family in sorted({decision_family(r) for r in panel}):
        subset = [r for r in panel if decision_family(r)==family]
        output[family] = dict(questions=len(subset),correct_next={
            name:sum(a['correct_decision'] for r in subset for a in model[id_of(r)]['answers'])
            for name,model in models.items()
        })
    return output


def resampling_interval(a,b):
    """Pair by question within each cohort, then resample question-level effects."""
    rng = Random(41272)
    delta = [y-x for x,y in zip(a,b,strict=True)]
    draws = sorted(mean(rng.choices(delta,k=len(delta))) for _ in range(5000))
    return [draws[125],draws[-126]]


def calculate(panel, model, cached):
    """Compare fixed-prefix runs and the archived unassisted outcomes."""
    scored = [r for r in panel if len(model[id_of(r)]['answers'])==SAMPLES]
    native = [r for r in scored if complete(model[id_of(r)]['answers'])]
    attempts = [a for r in scored for a in model[id_of(r)]['answers']]
    native_attempts = [a for r in native for a in model[id_of(r)]['answers']]
    counts = [sum(a['reward'] for a in model[id_of(r)]['answers']) for r in native]
    teacher = [model[id_of(r)]['decision_logprobs'] for r in scored]
    plain = [cached[key(r)] for r in native if complete(cached[key(r)]['answers'])]
    return dict(
        questions=len(scored),native_questions=len(native),
        local_decision_accuracy=mean(a['correct_decision'] for a in attempts),
        exact_decision_token_accuracy=mean(a['exact_decision_tokens'] for a in attempts),
        old_wrong_decision_rate=mean(a['original_wrong_decision'] for a in attempts),
        local_decision_at_least_once=sum(any(a['correct_decision'] for a in model[id_of(r)]['answers'])
                                         for r in scored),
        greedy_correct_decision=sum(model[id_of(r)]['greedy']['correct_decision'] for r in scored),
        parseable=mean(a['parseable'] is True for a in native_attempts),
        pass_rates={str(k):mean(pass_at_k(n,SAMPLES,k) for n in counts) for k in (1,4,8)},
        groups_solved=sum(n>0 for n in counts),
        correct_decision_on_wrong_sql=sum(a['correct_decision'] and a['reward']==0 for a in native_attempts),
        greedy_correct_sql=sum(model[id_of(r)]['greedy']['reward']==1 for r in native),
        unassisted_groups=len(plain),
        unassisted_pass1=mean(sum(a['reward'] for a in r['answers'])/SAMPLES for r in plain) if plain else None,
        unassisted_pass8=mean(any(a['reward'] for a in r['answers']) for r in plain) if plain else None,
        unassisted_parseable=mean(a['parseable'] is True for r in plain for a in r['answers']) if plain else None,
        teacher_forced=dict(correct=mean(x['correct'] for x in teacher),
                            wrong=mean(x['wrong'] for x in teacher),
                            margin=mean(x['correct']-x['wrong'] for x in teacher)),
    )


def id_of(row):
    return row['cohort'],row['example'],row['budget']


def complete(answers):
    return len(answers)==SAMPLES and all(a['reward'] in (0,1) for a in answers)


def main():
    deck = json.loads((ARTIFACTS/'deck.json').read_text())
    panel = deck['rows']
    sha = sha256(json.dumps(panel,separators=(',',':')).encode()).hexdigest()
    remote = modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
    with ThreadPoolExecutor(max_workers=2) as pool:
        raw = dict(zip(MODELS,pool.map(lambda name:fetch(remote,name),MODELS),strict=True))
    tokenizer = Tokenizer.from_file('/private/tmp/sqlgen-sft1-probe-tokenizer.json')
    models = {}
    for name,receipts in raw.items():
        if receipts['prefix_sha256']!=sha or list(map(id_of,receipts['outputs']))!=list(map(id_of,panel)):
            raise ValueError('Conditioned evaluations used different prefixes or ordering')
        models[name] = {}
        for row,outcome in zip(panel,receipts['outputs'],strict=True):
            models[name][id_of(row)] = dict(outcome,
                answers=[evidence(tokenizer,row,a) for a in outcome['answers']],
                greedy=evidence(tokenizer,row,outcome['greedy']))
    selection = json.loads(Path('artifacts/rl/localized-dpo-1000/selection.json').read_text())
    held = json.loads(Path('artifacts/rl/sql-mined-preference/balanced-validation/panel.json').read_text())['panel']
    baseline_records = baseline(held,selection['development'])['heldout']['step8']
    final = Path('artifacts/rl/localized-dpo-1000/arms/local_dpo/validation/step-164')
    final_records = index(r for path in final.glob('lane-*/heldout.json') for r in json.loads(path.read_text()))
    cached = dict(step8=baseline_records,scaled_final=final_records)
    result = {}
    for scope in ('unsolved','mixed'):
        rows = [r for r in panel if r['cohort']==scope]
        usable = [r for r in rows if all(complete(m[id_of(r)]['answers']) for m in models.values())]
        summaries = {name:calculate(usable,model,cached[name]) for name,model in models.items()}
        local = [[mean(a['correct_decision'] for a in models[name][id_of(r)]['answers']) for r in usable]
                 for name in MODELS]
        native = [[mean(a['reward'] for a in models[name][id_of(r)]['answers']) for r in usable]
                  for name in MODELS]
        deltas = {}
        for r in usable:
            k = id_of(r)
            left,right = [models[m][k]['answers'] for m in MODELS]
            deltas[str(k)] = dict(correct_decisions=[sum(a['correct_decision'] for a in y) for y in (left,right)],
                                  correct_sql=[sum(a['reward'] for a in y) for y in (left,right)])
        result[scope] = dict(planned=len(rows),scored=len(usable),
                             categories=dict(Counter(r['component'] or 'multiple_changes' for r in usable)),
                             decision_families=by_decision_family(usable,models),
                             scores=summaries,local_delta_interval=resampling_interval(*local),
                             native_delta_interval=resampling_interval(*native),per_question=deltas)
    (ARTIFACTS/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    for scope,data in result.items():
        print(scope,data['scored'],data['categories'],data['scores'],flush=True)
    (ARTIFACTS/'scored-examples.json').write_text(json.dumps(
        {m:list(rows.values()) for m,rows in models.items()},indent=2)+'\n')


if __name__=='__main__':
    main()
