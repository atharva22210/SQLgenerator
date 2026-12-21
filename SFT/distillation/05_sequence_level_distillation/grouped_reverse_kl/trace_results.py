"""Check same-model replays before interpreting cross-checkpoint trace swaps."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys


def compare(before, after, replay, output):
    """Read three scored.json files and write a paired CSV without reasoning text.

    Columns name the reasoning donor first and the SQL generator second.
    Flag changed self-replays so a batch-sensitive result can be excluded.
    """
    archives = [json.loads(Path(p).read_text()) for p in (before, after)]
    groups = defaultdict(dict)
    for r in json.loads(Path(replay).read_text()):
        group = groups[r['original_index']]
        pair = (r['donor'], r['decoder'])
        if pair in group:
            raise ValueError('Duplicate intervention')
        original = archives[r['donor']][r['original_index']]
        if any(original[k] != r[k] for k in ('reference', 'context', 'source_id', 'budget')):
            raise ValueError('Fixture differs')
        if r['text'].partition('</think>')[0] != original['text'].partition('</think>')[0]:
            raise ValueError('Reasoning prefix differs')
        group[pair] = r
    results = []
    for index, group in groups.items():
        base = group[0, 0]
        record = dict(source_id=base['source_id'], cohort=base['cohort'], budget=base['budget'])
        for model in (0, 1):
            old, new = archives[model][index], group[model, model]
            record[f'replay_{model}'] = old['generated_sql'] == new['generated_sql']
            record[f'verdict_{model}'] = old['correct'] == new['correct']
        for donor, decoder, label in [(0, 0, 'sft_sft'), (0, 1, 'sft_kl'), (1, 0, 'kl_sft'), (1, 1, 'kl_kl')]:
            row = group[donor, decoder]
            record[label] = int(row['correct'])
            record[label+'_sql'] = row['generated_sql']
        results.append(record)
    if Counter(r['cohort'] for r in results) != dict(thinking_loss=40, zero_loss=14):
        raise ValueError('Unexpected diagnostic selection')
    with Path(output).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print('exact SQL and verdict replays', [sum(r[f'{k}_{i}'] for r in results)
                                           for k in ('replay', 'verdict') for i in (0, 1)])
    for cohort in ('thinking_loss', 'zero_loss'):
        for budget in ('all', 'low', 'medium', 'high'):
            subset = [r for r in results if r['cohort']==cohort and budget in ('all', r['budget'])]
            print(cohort, budget, len(subset), Counter((r['sft_sft'], r['sft_kl'], r['kl_sft'], r['kl_kl'])
                                                      for r in subset))


if __name__ == '__main__':
    compare(*sys.argv[1:])
