"""Summarize held-out trace scores separately from sampled training advantages."""
import csv
import sys
import re,json
from collections import defaultdict
from pathlib import Path
def compare_training(directory):
    """Match TRAIN draws within one prompt using two narrow text markers."""
    root = Path(directory)
    labels = {(r['step'], r['group'], r['draw']): r for r in json.loads((root/'training.json').read_text())}
    matches = defaultdict(list)
    for step, batch in enumerate(json.loads((root/'rollouts.json').read_text()), 1):
        for row in batch:
            if row['kind'] != 'sql' or row['budget']=='zero':
                continue
            verdict = labels[step, row['prompt_id'], row['draw']]
            thought = re.search(r'<think>(.*?)</think>', row['decoded_text'], re.S)
            if not thought:
                continue
            # Separate the model's common introductory question paraphrase.
            parts = re.split(r'\bwe need to\b', thought[1], maxsplit=1, flags=re.I)
            if len(parts)!=2:
                continue
            plan = parts[1].lower()
            ref = verdict['reference']
            markers = {}
            if re.search(r'\bgroup\s+by\b', ref, re.I):
                markers['group'] = bool(re.search(r'\b(group|grouped|grouping|each|per)\b', plan))
            years = set(re.findall(r'\b(?:19|20)\d{2}\b', ref))
            if years:
                markers['year'] = all(y in plan for y in years)
            for marker, present in markers.items():
                sql = verdict['generated_sql']
                carried = (bool(re.search(r'\bgroup\s+by\b', sql, re.I)) if marker=='group'
                           else all(y in sql for y in years))
                matches[marker, row['prompt_id']].append((present, row['advantage'], sql,
                                                         verdict['correct'], carried))
    for marker in ('group','year'):
        groups = [v for (name,_),v in matches.items() if name==marker and len({x[0] for x in v})==2]
        pairs = [(a,b) for v in groups for a in v for b in v if a[0] and not b[0] and a[1]!=b[1]]
        def tally(rows):
            return sum(a[1]>b[1] for a,b in rows),len(rows)
        print(marker,len(groups),tally(pairs),tally([(a,b) for a,b in pairs if a[2] and a[2]==b[2]]),
              tally([(a,b) for a,b in pairs if a[3]==b[3]]))
        print('SQL marker only with plan / only without',
              sum(a[4] and not b[4] for a,b in pairs), sum(b[4] and not a[4] for a,b in pairs))
        print('omission positive / total',
              sum(x[1]>0 for g in groups for x in g if not x[0]),
              sum(1 for g in groups for x in g if not x[0]))


def compare_scores(path):
    """Compare donor 1 (trained) with donor 0 (SFT) at each fixed SQL ending."""
    with Path(__file__).with_name('TraceReview.csv').open() as stream:
        categories = {int(r['source_id']): r['primary_change'] for r in csv.DictReader(stream)}
    rows = json.loads(Path(path).read_text())
    index = {(r['source_id'],r['tokens'],r['trace'],r['sql']): r for r in rows}
    tokens = sorted({r['tokens'] for r in rows})
    if len(index) != len(rows) or len(index) != 4 * len(categories) * len(tokens):
        raise ValueError('Expected each crossed pair exactly once per snapshot')
    for t in tokens:
        for label, cases in [('all', list(categories)), ('omissions', [k for k,v in categories.items()
                              if v in ('filter lost', 'grouping lost')])]:
            for a,b in [(0,0),(1,1),(0,1)]:
                pairs = [(index[k,t,0,a], index[k,t,1,b]) for k in cases]
                print(t,label,a,b,len(cases),{field: sum(y[field]>x[field] for x,y in pairs)
                                              for field in ('teacher_lp','raw','reward')})
                print('ties',sum(y['reward']==x['reward'] for x,y in pairs))
                print('teacher favors SFT but reward favors trained',
                      sum(x['teacher_lp']>y['teacher_lp'] and y['reward']>x['reward'] for x,y in pairs))


if __name__ == '__main__':
    compare_scores(sys.argv[1])
    compare_training(sys.argv[2])
