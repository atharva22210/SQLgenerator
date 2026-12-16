"""Only the five requested evaluation metric groups, paired to the initializer."""
from collections import defaultdict
import math


def evaluation_metrics(rows,baseline):
    """Summarize raw judgments with identical unique IDs; never report strict/KD.

    SQL correctness is fixture-result agreement. Abstention correctness remains
    the existing explicit-refusal-plus-format proxy, not a semantic judge.
    False abstention is the explicit-refusal detector on answerable SQL rows.
    Quantiles use parsed thinking lengths only; all outputs remain in accuracy
    and adherence denominators. Counts pair raw correctness, not strict success.
    """
    left={r['id']:r for r in baseline};right={r['id']:r for r in rows}
    if len(left)!=len(baseline) or len(right)!=len(rows) or left.keys()!=right.keys():
        raise ValueError('Evaluation requires identical unique initializer/current IDs')
    groups=defaultdict(list)
    for row in rows:
        before=left[row['id']]
        if (row['kind'],row['budget'])!=(before['kind'],before['budget']):
            raise ValueError('Initializer/current prompt kind or budget differs')
        groups[row['kind']+'/'+row['budget']].append(row)
    output={}
    for name,items in groups.items():
        n=len(items);kind=items[0]['kind']
        result={k:sum(bool(r[k]) for r in items)/n for k in ('format_adherent','length_adherent')}
        result['n']=n
        if kind=='sql':
            result['sql_execution_accuracy']=sum(bool(r['correct']) for r in items)/n
            result['false_abstention']=sum(bool(r['abstention_detected']) for r in items)/n
        else:result['abstention_correctness_proxy']=sum(bool(r['correct']) for r in items)/n
        lengths=sorted(r['thinking_tokens'] for r in items if r['thinking_tokens'] is not None)
        for key,q in [('reasoning_tokens_median',.5),('reasoning_tokens_p90',.9)]:
            result[key]=lengths[max(0,math.ceil(q*len(lengths))-1)] if lengths else None
        result['correct_to_wrong']=sum(bool(left[r['id']]['correct']) and not r['correct'] for r in items)
        result['wrong_to_correct']=sum(not left[r['id']]['correct'] and bool(r['correct']) for r in items)
        output[name]=result
    return output
