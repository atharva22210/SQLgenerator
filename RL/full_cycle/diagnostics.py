"""Keep validity, correctness, length, and top-up evidence beside each update."""

from collections import Counter
from statistics import mean

from RL.baseline_goldilocks.metrics import pass_at_k
from .plan import INITIAL, reward_state


def rollout_evidence(groups, retain_tokens=False):
    """Write answer-level measurements with the original question and group boundaries.

    Token IDs are private run artifacts, useful for comparing correct and
    incorrect SQL for identical questions after the experiment.
    """
    result = []
    for group in groups:
        answers = []
        for index, answer in enumerate(group['answers']):
            result_row = {key: answer.get(key) for key in ('reward','reason','adherent','formatted','parseable',
                          'reasoning_tokens','sql_tokens','truncated','retry','diagnostic_sql')}
            result_row.update(topup=index>=INITIAL, response_tokens=len(answer['ids']))
            if retain_tokens:
                result_row['ids'] = answer['ids']
            answers.append(result_row)
        result.append(dict(example=group['example'], source=group['source'], budget=group['budget'],
                           initial_state=group['initial_state'], final_state=reward_state(answers),
                           answers=answers))
    return result


def update_metrics(records, waves):
    """Return constant-group rescue, answer behavior, and the extra collection cost."""
    before = Counter(row['initial_state'] for row in records)
    after = Counter(row['final_state'] for row in records)
    rescue = sum(row['initial_state'] in ('all_correct','all_wrong') and row['final_state']=='mixed'
                 for row in records)
    answers = [a for row in records for a in row['answers']]
    reasoning = [a['reasoning_tokens'] for a in answers if a['reasoning_tokens'] is not None]
    constant = before['all_correct']+before['all_wrong']
    return dict(
        initial_mixed_fraction=before['mixed']/len(records),
        final_mixed_fraction=after['mixed']/len(records),
        rescued_groups=rescue,
        eligible_constant_groups=constant,
        rescue_rate=rescue/max(1,constant),
        responses=len(answers), additional_answers=sum(a['topup'] for a in answers),
        additional_tokens=sum(a['response_tokens'] for a in answers if a['topup']),
        unresolved=sum(a['reward'] is None for a in answers),
        retries=sum(bool(a['retry']) for a in answers),
        adherent=mean(a['adherent'] for a in answers),
        formatted=mean(a['formatted'] for a in answers),
        parseable=mean(a['parseable'] for a in answers),
        truncation=mean(a['truncated'] for a in answers),
        reasoning_tokens_mean=mean(reasoning) if reasoning else 0.,
        reasoning_unparsed=sum(a['reasoning_tokens'] is None for a in answers),
        sql_tokens_mean=mean(a['sql_tokens'] for a in answers),
        generation_s=sum(w['generation_s'] for w in waves),
        verifier_s=sum(w['verifier_s'] for w in waves),
        wait_s=sum(w['wait_s'] for w in waves),
        topup_generation_s=sum(w['generation_s'] for w in waves[1:]),
    )


def sampled_summary(records):
    """Score the same fixed eight-rollout holdout slice before and after training."""
    scored = [r for r in records if r['final_state']!='unresolved']
    positives = [sum(a['reward'] for a in r['answers']) for r in scored]
    return dict(groups=len(records), scored=len(scored),
                mixed=sum(0<c<INITIAL for c in positives),
                pass_rates={str(k):mean(pass_at_k(c,INITIAL,k) for c in positives) if positives else None
                            for k in (1,4,8)})
