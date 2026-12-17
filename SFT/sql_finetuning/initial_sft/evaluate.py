"""Score saved SFT completions independently of GPU generation."""
import argparse
import json
from pathlib import Path
import re

from pretraining_experiments.sft_data_analysis.messages import BUDGET_CAPS

BUDGET = re.compile(r'<budget>(zero|low|medium|high)</budget>\s*')
THINK = re.compile(r'<think>(.*?)</think>\s*', re.DOTALL)
THINK_TAG = re.compile(r'</?think\b', re.IGNORECASE)
SQL = re.compile(r'<sql>(.*?)</sql>', re.DOTALL)
BARE_SQL = re.compile(r'(?:SELECT|WITH)\b', re.IGNORECASE)


def score_completion(text, budget, kind, stop_reason, tokenizer):
    """Score one decoded assistant completion with its requested budget and kind.

    kind is sql or abstention. stop_reason is eos or a generation limit reason.
    Retokenize thinking content without tags or added special tokens. A ceiling
    violation can coexist with valid response structure. Extract SQL separately
    so a missing budget tag alone cannot turn a correct query into a SQL error.
    """
    cap = BUDGET_CAPS[budget]
    if kind not in ('sql', 'abstention'):
        raise ValueError('Expected sql or abstention')
    body = text.strip()
    marker = BUDGET.match(body)
    if marker:
        body = body[marker.end():]
    thought = THINK.match(body)
    if thought:
        reasoning = thought[1].strip()
        body = body[thought.end():]
        length = len(tokenizer.encode(reasoning, add_special_tokens=False))
        thinking_valid = budget != 'zero' and bool(reasoning) and not THINK_TAG.search(reasoning)
    else:
        length = None if THINK_TAG.search(body) else 0
        thinking_valid = budget == 'zero'
    thinking_valid = thinking_valid and not THINK_TAG.search(body)
    completed = stop_reason == 'eos'
    wrapped = SQL.fullmatch(body)
    matches = SQL.findall(body)
    sql = matches[0].strip() if len(matches) == 1 else ''
    if not matches and BARE_SQL.match(body):
        sql = body
    final_valid = bool(wrapped and sql) if kind == 'sql' else bool(
        body and not matches and not re.search(r'</?sql\b', body, re.IGNORECASE)
        and not BARE_SQL.match(body)
    )
    ceiling_ok = length is not None and length <= cap
    return dict(
        thinking_tokens=length,
        ceiling_ok=ceiling_ok,
        length_adherent=completed and thinking_valid and ceiling_ok,
        format_adherent=completed and bool(marker and marker[1] == budget)
        and thinking_valid and final_valid,
        generated_sql=sql,
    )


def score_predictions(fixtures, predictions, tokenizer, *, mysql=False):
    """Join saved generations to a frozen panel by index and score each row.

    Expect one prediction per fixture with completion and stop_reason. Each
    fixture has index, kind and budget. SQL fixtures eligible for MySQL also
    provide context (CREATE and INSERT statements), reference and group.
    Set mysql only with a disposable MySQL service configured for the pilot.
    """
    lookup = {row['index']: row for row in fixtures}
    prediction_ids = {row['index'] for row in predictions}
    if (len(lookup) != len(fixtures) or len(prediction_ids) != len(predictions)
            or prediction_ids != lookup.keys()):
        raise ValueError('Expected one prediction per uniquely indexed fixture')

    results = []
    eligible = []
    for row in predictions:
        fixture = lookup[row['index']]
        kind, budget = fixture['kind'], fixture['budget']
        score = score_completion(row['completion'], budget, kind, row['stop_reason'], tokenizer)
        results.append(dict(row, kind=kind, budget=budget, **score))
        if kind == 'sql' and fixture.get('mysql_eligible', True):
            eligible.append(results[-1])

    if mysql and eligible:
        from pretraining_experiments.mysql_sft_pilot.judge import judge_rows

        judged = judge_rows(fixtures, eligible)
        by_id = {row['index']: row for row in judged}
        for row in results:
            if row['index'] in by_id:
                row.update(by_id[row['index']])
                row['joint_sql_success'] = (
                    row['correct'] and row['format_adherent'] and row['length_adherent']
                )
    return results


def main():
    """Read a JSON panel and completion file and write per-example scores."""
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('panel', 'predictions', 'tokenizer', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--mysql', action='store_true', help='Also score eligible SQL on MySQL')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')
    fixtures = json.loads(args.panel.read_text())['rows']
    predictions = json.loads(args.predictions.read_text())['rows']
    results = score_predictions(fixtures, predictions, load_tokenizer(args.tokenizer), mysql=args.mysql)
    with args.output.open('x') as output:
        json.dump({'rows': results}, output, indent=2)


if __name__ == '__main__':
    main()
