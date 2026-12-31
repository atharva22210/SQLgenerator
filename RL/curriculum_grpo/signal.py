"""Separate a changing mix of training visits from performance on a fixed panel."""

import json
from collections import Counter
from pathlib import Path

from .schedule import scores_after


def signal(folder):
    """Read 96 updates per run and keep the initial Low score fixed across passes."""
    logs = [list(map(json.loads, (p/'history.jsonl').read_text().splitlines()))
            for p in (folder, folder/'baseline')]
    scores = scores_after({}, json.loads((folder/'profile.json').read_text()))
    summaries = []
    for i in range(4):
        rows = [r for j in range(1,25) for r in
                json.loads((folder/f'rollouts/{24*i+j:03}.json').read_text())['questions']]
        counts = Counter(r['initial_state'] for r in rows)
        hard = [r for r in rows if scores.get(r['example']) == 0]
        result = dict(states=dict(counts), zero_visits=len(hard),
                      zero_wrong=sum(r['initial_state']=='all_wrong' for r in hard))
        for name, h, field in [('curriculum',logs[0],'initial_mixed_fraction'),
                               ('first8',logs[1],'initial_mixed_fraction'),
                               ('adaptive',logs[1],'final_mixed_fraction')]:
            window = h[24*i:24*i+24]
            if sum(r['questions'] for r in window) != len(rows):
                raise ValueError('Inconsistent pass size')
            # The 24th update has nine visits. Weight the rates by visits.
            result[name] = sum(r[field]*r['questions'] for r in window)/len(rows)
        summaries.append(result)
    return logs, summaries


def draw(folder):
    """Write a self-contained figure with raw updates, pass means and exposure counts."""
    logs, passes = signal(folder)
    (folder/'signal.json').write_text(json.dumps(passes, indent=2))
    ink, teal, orange, blue = '#152e40', '#00776d', '#bc4a1e', '#435eae'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 810" width="1040" height="810">',
           '<rect width="1040" height="810" fill="white"/>',
           '<g font-family="Arial,sans-serif" fill="'+ink+'">']

    def label(x,y,value,size=16,color=ink,bold=400,anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}" fill="{color}">{value}</text>')

    def line(x,y,x2,y2,color,width=1):
        svg.append(f'<path d="M{x},{y} L{x2},{y2}" stroke="{color}" stroke-width="{width}"/>')

    label(36,43,'How much of each batch gave GRPO a comparison?',30,ink,700)
    label(36,76,'Mixed groups contain both correct and incorrect SQL answers. Each pass contains 1,481 training visits.',17)
    for x,c,v in [(40,teal,'Curriculum · 8'),(301,blue,'Adaptive · first 8'),(570,orange,'Adaptive · after top-ups')]:
        line(x,112,x+32,112,c,5)
        label(x+43,118,v,17,c,700)
    for tick in range(0,101,20):
        y = 405 - tick*2.55
        line(92,y,1000,y,'#dce4e8')
        label(78,y+5,f'{tick}%',14,ink,400,'end')
    for i,p in enumerate(passes):
        x = 92+i*227
        line(x,150,x,405,'#cad6db')
        label(x+113,432,f'Pass {i+1}   ·   {24*i+1}–{24*i+24}',16,ink,700,'middle')
        for j,r in enumerate(logs[0][24*i:24*i+24]):
            svg.append(f'<circle cx="{x+5+j*9.43}" cy="{405-255*r["initial_mixed_fraction"]}" r="3.1" fill="{teal}" opacity=".42"/>')
        for name,c in [('curriculum',teal),('first8',blue),('adaptive',orange)]:
            y = 405-255*p[name]
            line(x+4,y,x+223,y,c,4)
            label(x+113,y+(20 if name=='curriculum' and i==1 else -8),f'{p[name]:.1%}',16,c,700,'middle')
    label(92,462,'Dots show each curriculum update. Lines show pass averages weighted by the number of visits.',15)
    label(36,520,'Why did all-wrong groups increase?',25,ink,700)
    label(36,551,'Orange shows all-wrong visits to questions that already scored 0/8 during the initial Low-budget profile.',16)
    for i,p in enumerate(passes):
        y=578+42*i
        wrong=p['states']['all_wrong']
        n=p['zero_wrong']
        label(36,y+17,f'Pass {i+1}',16,ink,700)
        svg.append(f'<rect x="119" y="{y}" width="{wrong*.72}" height="22" fill="#96aab6"/>')
        svg.append(f'<rect x="119" y="{y}" width="{n*.72}" height="22" fill="{orange}"/>')
        label(132+wrong*.72,y+17,f'{wrong} total · {n} from 0/8',16,ink,700)
    label(36,778,'These batches changed in difficulty. Use the same held-out questions at each checkpoint to measure regression.',16)
    (folder/'signal.svg').write_text('\n'.join(svg+['</g></svg>']))


if __name__ == '__main__':
    import sys
    draw(Path(sys.argv[1]))
