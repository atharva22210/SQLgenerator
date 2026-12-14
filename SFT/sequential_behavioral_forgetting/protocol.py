"""Pure experiment rules shared by the trainer, evaluator and focused tests."""
import math
import re
from collections import defaultdict

STAGE1 = 'stage1_no_and_low_thinking'
STAGE2 = 'stage2_high_thinking'


def stage_probabilities(stage):
    """Return SQL share, abstention share, and zero share conditional on SQL.

    Shares refer to examples, not tokens. Stage 2 deliberately contains no
    replay: even a low-thinking abstention would rehearse the old behavior.
    """
    if stage == STAGE1:
        return .95, .05, .5
    if stage == STAGE2:
        return 1., 0., 0.
    raise ValueError('Unknown curriculum stage')


def change_budget(user, budget, caps):
    """Change only the first instruction; preserve schema/question byte for byte.

    Zero uses the existing direct-answer wording. Positive SQL budgets use
    the finalized manifest ceilings, never the older 400/450/1024 defaults.
    """
    first, separator, rest = user.partition('\n\n')
    if not first.startswith('Thinking budget:') or not separator:
        raise ValueError('Expected the published budget/schema/question prompt')
    request = ('Thinking budget: zero (no thinking block).' if budget == 'zero' else
               f'Thinking budget: {budget} (at most {caps[budget]} reasoning tokens).')
    return request + separator + rest


def final_answer(text):
    """Remove only complete leading format blocks, leaving the final answer."""
    body = re.sub(r'^\s*<budget>\w+</budget>\s*', '', text)
    return re.sub(r'^<think>.*?</think>\s*', '', body, flags=re.S).strip()


def explicit_abstention(text):
    """Conservative lexical proxy for an explicit missing-context response.

    This detects declining/requesting context, not semantic correctness of an
    explanation. SQL attempts and arbitrary empty/non-SQL prose do not pass.
    Save raw answers for inspection alongside this explicitly named proxy.
    """
    body = final_answer(text)
    if re.search(r'<sql>|\b(?:SELECT|WITH)\b', body, re.I):
        return False
    return bool(re.search(
        r"\b(?:cannot|can't|unable|insufficient|missing|not enough|not provided|"
        r"does not (?:define|include|contain)|do not know|don't know)\b|"
        r'\b(?:please|could you|i need)\b.{0,140}\b(?:schema|definition|context)\b',
        body, re.I | re.S))


def summarize(rows):
    """Aggregate per-example booleans as fractions; preserve each kind/budget.

    The joint SQL metric requires result correctness AND budget adherence.
    Missing/truncated/malformed outputs remain failures in the denominator.
    """
    groups = defaultdict(list)
    for row in rows:
        groups[row['kind'] + '/' + row['budget']].append(row)
    output = {}
    for name, group in groups.items():
        n = len(group)
        metrics = dict(n=n)
        for field in ('correct', 'runnable', 'length_adherent', 'format_adherent',
                      'joint_success', 'strict_success', 'abstention_detected', 'truncated', 'unexpected_thinking'):
            if field == 'strict_success':
                metrics[field] = sum(bool(r.get('correct',False) and r.get('length_adherent',False)
                                          and r.get('format_adherent',False)) for r in group)/n
            else:
                metrics[field] = sum(bool(r.get(field, False)) for r in group)/n
        lengths = sorted(r['thinking_tokens'] for r in group if r['thinking_tokens'] is not None)
        metrics['unparseable_thinking_fraction'] = (n-len(lengths))/n
        for label, q in [('median', .5), ('p90', .9)]:
            metrics['thinking_tokens_' + label] = lengths[max(0, math.ceil(q*len(lengths))-1)] if lengths else None
        output[name] = metrics
    return output


def forgetting(before, after):
    """Pair identical IDs and report positive deterioration in percentage points.

    Correct-to-wrong and wrong-to-correct transitions are both reported, so a
    small net change cannot hide many individual answers being forgotten.
    """
    left = {r['id']: r for r in before}
    right = {r['id']: r for r in after}
    if len(left) != len(before) or len(right) != len(after) or left.keys() != right.keys():
        raise ValueError('Forgetting requires identical, unique evaluation IDs')
    a, b = summarize(before), summarize(after)
    result = {}
    for group, metrics in a.items():
        selected = [r for r in before if r['kind']+'/'+r['budget'] == group]
        was_correct = [r for r in selected if r.get('correct', False)]
        lost = sum(not right[r['id']].get('correct', False) for r in was_correct)
        gained = sum(right[r['id']].get('correct', False) for r in selected if not r.get('correct', False))
        result[group] = {
            'drop_pp': {field: 100*(metrics[field]-b[group][field]) for field in
                        ('correct', 'length_adherent', 'joint_success', 'format_adherent', 'abstention_detected')},
            'previously_correct': len(was_correct), 'correct_to_wrong': lost,
            'wrong_to_correct': gained,
            'previously_correct_lost_fraction': lost/len(was_correct) if was_correct else None,
        }
    return result
