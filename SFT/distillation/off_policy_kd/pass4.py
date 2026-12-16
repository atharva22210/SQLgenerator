"""Four-candidate SQL execution pass rate, additional to greedy evaluation."""
from collections import defaultdict
import json
from pathlib import Path
import modal
from .train import image,volume

app=modal.App('sqlgen-d2-pass4')


def aggregate_pass4(rows):
    """Mean any-success over exactly four completed candidates per SQL prompt.

    Correctness is MySQL fixture-result agreement; format/budget adherence are
    separate metrics. Unfinished/unrunnable candidates fail. n=k=4 means the
    usual pass@k estimator reduces to this observed any-success fraction.
    """
    groups=defaultdict(dict)
    for row in rows:
        if row['kind']!='sql':raise ValueError('pass@4 is SQL-only')
        index=row['candidate_index'];key=row['original_id']
        if index not in range(4) or index in groups[key]:raise ValueError('Duplicate/invalid candidate index')
        groups[key][index]=row
    totals=defaultdict(lambda:[0,0])
    for values in groups.values():
        if set(values)!=set(range(4)):raise ValueError('Missing pass@4 candidate')
        budgets={row['budget'] for row in values.values()}
        if len(budgets)!=1:raise ValueError('Candidate budgets differ')
        budget=next(iter(budgets));totals['sql/'+budget][1]+=1
        totals['sql/'+budget][0]+=int(any(r['correct'] and not r['truncated'] for r in values.values()))
    return {key:dict(pass_at_4=passed/n,n=n) for key,(passed,n) in totals.items()}


@app.function(image=image,volumes={'/vol':volume},cpu=1,memory=4096,timeout=600)
def flatten_candidates(evaluation_name):
    """Adapt sampled candidates to the existing isolated MySQL judgment format.

    Preserve original prompt IDs and add unique per-candidate IDs. Every
    candidate remains in the denominator, including empty/truncated answers.
    No extra inference/export or fabricated replacement response is performed.
    """
    volume.reload();source=Path('/vol/sft/evaluations')/evaluation_name
    panel=json.loads((source/'fixtures.json').read_text())
    expected=[i for i,row in enumerate(panel) if row['kind']=='sql']
    outputs=[];fixtures=[]
    for start in range(0,len(expected),64):
        group=json.loads((source/f'pass4-generations-{start}.json').read_text())
        if [r['original_index'] for r in group]!=expected[start:start+64]:
            raise ValueError('pass@4 sampling order differs from evaluation panel')
        for sample in group:
            original=panel[sample['original_index']]
            if len(sample['candidates'])!=4:raise ValueError('Need exactly four candidates')
            for i,candidate in enumerate(sample['candidates']):
                fixtures.append(dict(original,index=len(fixtures),original_id=original['id'],
                    candidate_index=i,id=original['id']+f':sample-{i}'))
                outputs.append(candidate)
    out=source.parent/(evaluation_name+'-pass4');out.mkdir(parents=True,exist_ok=True)
    path=out/'fixtures.json'
    if path.exists() and json.loads(path.read_text())!=fixtures:
        raise ValueError('Existing pass@4 panel differs')
    path.write_text(json.dumps(fixtures))
    (out/'sampling.json').write_bytes((source/'pass4-sampling.json').read_bytes())
    for start in range(0,len(outputs),256):
        path=out/f'generations-{start}.json';part=outputs[start:start+256]
        if path.exists() and json.loads(path.read_text())!=part:
            raise ValueError('Saved pass@4 candidate shard differs')
        path.write_text(json.dumps(part))
    volume.commit();return out.name
