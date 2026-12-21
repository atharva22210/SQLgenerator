"""Compare archived rollouts and held-out scores without sampling new answers."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import mean, median
import sys

from tokenizers import Tokenizer


def _pairs(groups, field):
    """Orient each same-prompt pair short first. Skip length or advantage ties."""
    for group in groups:
        for a, b in combinations(group, 2):
            if a[field] is None or b[field] is None or a[field] == b[field] or a['advantage'] == b['advantage']:
                continue
            yield (a, b) if a[field] < b[field] else (b, a)


def _score(pairs):
    return sum(a['advantage'] > b['advantage'] for a, b in pairs), len(pairs)


def audit(directory):
    """Read tokenizer.json, rollouts.json (batches in step order), training.json
    (MySQL verdicts), and before/after.json (original-panel scored rows).
    Print pair counts and matched evaluation medians by requested budget.
    """
    root = Path(directory)
    def read(name):
        return json.loads((root / f'{name}.json').read_text())

    tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
    def length(text):
        return len(tokenizer.encode(text.strip(), add_special_tokens=False).ids)

    scored = {(r['step'], r['group'], r['draw']): r for r in read('training')}
    groups = defaultdict(list)
    for step, batch in enumerate(read('rollouts'), 1):
        for r in batch:
            if r['kind'] != 'sql':
                continue
            verdict = scored.pop((step, r['prompt_id'], r['draw']))
            if r['advantage'] != verdict['advantage'] or not r['completed']:
                raise ValueError('Expected matched, completed SQL draws')
            thought = re.search(r'<think>(.*?)</think>', r['decoded_text'], re.S)
            r['thinking'] = length(thought[1]) if thought else None
            r['sql'] = verdict['generated_sql']
            r['query'] = length(r['sql']) if r['sql'] else None
            r['correct'] = verdict['correct']
            groups[r['prompt_id']].append(r)
    if scored or len(groups) != 341 or any(len(g) != 4 for g in groups.values()):
        raise ValueError('Incomplete rollout groups')
    before, after = [{r['id']: r for r in read(file)} for file in ('before', 'after')]
    if before.keys() != after.keys() or len(before) != 3637:
        raise ValueError('Expected original SQL panel and separate zero panel')
    for budget in ('zero', 'low', 'medium', 'high', 'pooled'):
        subset = [g for g in groups.values() if budget in (g[0]['budget'], 'pooled')]
        print(budget, len(subset))
        for field in ('response_tokens', 'thinking', 'query'):
            pairs = list(_pairs(subset, field))
            same = [(a,b) for a,b in pairs if a['correct'] == b['correct']]
            identical = [(a,b) for a,b in pairs if a['sql'] and a['sql'] == b['sql']]
            wrong = [(a,b) for a,b in pairs if not a['correct'] and b['correct']]
            print(field, 'all', _score(pairs), 'same outcome', _score(same),
                  'identical SQL', _score(identical), 'only longer correct', _score(wrong))
            if identical and field == 'thinking':
                # Pairs sharing a draw are dependent. Also give each prompt one vote.
                margins = defaultdict(list)
                for a, b in identical:
                    margins[a['prompt_id']].append(a['raw_reward'] - b['raw_reward'])
                print('prompts favoring shorter on mean margin',
                      sum(mean(vals) > 0 for vals in margins.values()), len(margins))
                print('negative advantages short/long',
                      [sum(pair[i]['advantage'] < 0 for pair in identical) for i in (0, 1)])
                print('opposite signs, short positive/long positive',
                      sum(a['advantage'] > 0 > b['advantage'] for a,b in identical),
                      sum(b['advantage'] > 0 > a['advantage'] for a,b in identical))
                for key in ('teacher_log_probability', 'sampled_student_log_probability', 'raw_reward'):
                    print(key, 'mean short minus long', round(mean(a[key]-b[key] for a,b in identical), 2))
        if budget == 'pooled':
            continue
        rows = [(a,after[k]) for k,a in before.items() if a['budget'] == budget]
        for label, selected in [('all', rows), ('lost', [(a,b) for a,b in rows if a['correct'] and not b['correct']]),
                                ('gain', [(a,b) for a,b in rows if b['correct'] and not a['correct']])]:
            parsed = [(a['thinking_tokens'],b['thinking_tokens']) for a,b in selected
                      if a['thinking_tokens'] is not None and b['thinking_tokens'] is not None]
            print(label, len(selected), 'correct', [sum(pair[i]['correct'] for pair in selected) for i in (0,1)],
                  'parsed', len(parsed), 'medians', [median(x) for x in zip(*parsed)],
                  'shorter', sum(y<x for x,y in parsed), 'median change', median(y-x for x,y in parsed))


if __name__ == '__main__':
    audit(sys.argv[1])
