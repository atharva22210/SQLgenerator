"""Compare zero and assigned reasoning budgets on the same original-panel sources."""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys

from tokenizers import Tokenizer


def _index(rows, zero):
    subset = [r for r in rows if r['kind'] == 'sql' and (r['budget'] == 'zero') == zero]
    index = {r['source_id']: r for r in subset}
    if len(index) != len(subset):
        raise ValueError('Duplicate source within a mode')
    return index


def _state(row):
    # Only C↔W transitions compare two runnable queries.
    if row['correct']:
        return 'C'
    return 'W' if row['runnable'] else 'F'


def audit(directory, output):
    """Read before/after.json scores, prompts.json and tokenizer.json from directory.

    Write one CSV row per source with four SQL outputs and their MySQL outcomes.
    The original reasoning budget varies by source. Zero is paired separately
    with low, medium or high, never all three for the same source.
    """
    root = Path(directory)
    def read(name):
        return json.loads((root / f'{name}.json').read_text())

    tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
    prompts = read('prompts')
    before, after = read('before'), read('after')
    z0, z1, t0, t1 = [_index(rows, zero) for zero in (True, False) for rows in (before, after)]
    if z0.keys() != z1.keys() or t0.keys() != t1.keys() or not z0.keys() <= t0.keys():
        raise ValueError('Missing matched sources')
    records = []
    for key in z0:
        rows = [z0[key], z1[key], t0[key], t1[key]]
        if len({(r['reference'], r['context']) for r in rows}) != 1:
            raise ValueError('Reference or fixture changed')
        if any(rows[i]['id'] != rows[i+1]['id'] or rows[i]['budget'] != rows[i+1]['budget']
               or rows[i]['index'] != rows[i+1]['index'] for i in (0, 2)):
            raise ValueError('Checkpoint panels differ')
        lines = [tokenizer.decode(prompts[r['index']], skip_special_tokens=False).splitlines()
                 for r in (z1[key], t1[key])]
        if (lines[0][:1] + lines[0][2:] != lines[1][:1] + lines[1][2:] or
                any(not text[1].startswith('Thinking budget: ' + r['budget'] + ' ')
                    for text, r in zip(lines, (z1[key], t1[key])))):
            raise ValueError('Prompt mismatch outside the budget instruction')
        record = dict(source_id=key, budget=t1[key]['budget'], reference=t1[key]['reference'])
        for name, row in zip(('zero_before', 'zero_after', 'think_before', 'think_after'), rows):
            record[name] = _state(row)
            record[name+'_sql'] = row['generated_sql']
        # A literal can be mentioned without being understood. This flags examples for review.
        def years(text):
            return set(re.findall(r'\b(?:19|20)\d\d\b', text))
        missing = (years(record['reference']) & years(record['zero_after_sql'])) - years(record['think_after_sql'])
        thought = re.search(r'<think>(.*?)</think>', t1[key]['text'], re.S)
        record['missing_years'] = '|'.join(sorted(missing))
        record['mentioned_but_missing'] = '|'.join(sorted(missing & years(thought[1]))) if thought else ''
        records.append(record)
    if Counter(r['budget'] for r in records) != dict(low=192, medium=192, high=192):
        raise ValueError('Expected 192 paired sources per budget')
    for mode in ('zero', 'think'):
        print(mode, Counter(r[mode+'_before'] + r[mode+'_after'] for r in records))
    for budget in ('low', 'medium', 'high'):
        print(budget, [sum(r[field]=='C' for r in records if r['budget']==budget)
                       for field in ('zero_before', 'zero_after', 'think_before', 'think_after')])
    isolated = [r for r in records if r['zero_before']==r['zero_after']==r['think_before']=='C'
                and r['think_after']!='C']
    print('thinking-only losses from both correct', len(isolated),
          sum(bool(r['missing_years']) for r in isolated),
          sum(bool(r['mentioned_but_missing']) for r in isolated))
    with Path(output).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == '__main__':
    audit(*sys.argv[1:])
