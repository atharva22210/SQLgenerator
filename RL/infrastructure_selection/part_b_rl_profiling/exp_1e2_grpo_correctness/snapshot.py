"""Build a private offline snapshot without embedding prompts, SQL or token IDs."""
import json
from math import isclose
from pathlib import Path

BUDGETS = ('zero', 'low', 'medium', 'high')


def snapshot(row, groups):
    """Validate history against K=8 groups and expose only counts and lengths."""
    if len(groups) != 64 or any(len(g['answers']) != 8 for g in groups):
        raise ValueError('Expected 64 questions with eight answers each')
    questions = []
    for index, group in enumerate(groups, 1):
        answers = group['answers']
        if any(a['reward'] not in (0, 1) for a in answers):
            raise ValueError('Missing binary reward')
        questions.append(dict(number=index, budget=group['budget'],
                              correct=sum(a['reward'] for a in answers),
                              lengths=[len(a['ids']) for a in answers]))
    checks = dict(responses=512, generated_tokens=sum(sum(q['lengths']) for q in questions),
                  mean_reward=sum(q['correct'] for q in questions)/512,
                  mixed_fraction=sum(0 < q['correct'] < 8 for q in questions)/64,
                  all_correct=sum(q['correct']==8 for q in questions)/64,
                  all_wrong=sum(q['correct']==0 for q in questions)/64)
    for budget in BUDGETS:
        counts = [q['correct'] for q in questions if q['budget']==budget]
        if len(counts) != 16:
            raise ValueError('Expected 16 questions per budget')
        checks['reward_'+budget] = sum(counts)/128
    for key, value in checks.items():
        if not isclose(row[key], value, abs_tol=1e-7):
            raise ValueError(f'Batch disagrees with history for {key}')
    return dict(metrics=row, questions=questions)


def write_snapshot(row, groups, page):
    """Write the standalone 1E.2 HTML to page, keeping numeric history inspectable."""
    payload = json.dumps(snapshot(row, groups), allow_nan=False).replace('<', r'\u003c')
    template = Path(__file__).with_name('snapshot.html').read_text()
    page.write_text(template.replace('/*DATA*/', payload))
