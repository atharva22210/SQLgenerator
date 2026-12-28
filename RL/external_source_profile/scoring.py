"""Check upstream parity and summarize separate greedy and sampled results."""

from collections import Counter
from decimal import Decimal, InvalidOperation
from math import isclose

import sqlglot
from sqlglot import exp

from RL.baseline_goldilocks.metrics import pass_at_k
from RL.verifier.policy import extract_sql, typed_row


def reference_matches(row, result):
    """Match source gold execution before rewarding MySQL query equivalence.

    WikiSQL preserves duplicates and allows tiny binary-float aggregate drift.
    Verified SQL Rewards carries a scalar and the rounding precision declared
    by the author. Full typed MySQL equality still scores model rollouts.
    """
    if result['columns'] != 1:
        return False
    actual = [cell for (cell,) in result['rows']]
    if row['source'] == 'wikisql':
        expected = [typed_row(item)[0] for item in row['upstream_rows']]
        if Counter(map(tuple, actual)) == Counter(expected):
            return True
        if len(actual) != len(expected):
            return False
        left = sorted(float(value) for kind, value in actual if kind == 'number')
        right = sorted(float(value) for kind, value in expected if kind == 'number')
        return (Counter(tuple(c) for c in actual if c[0] != 'number')
                == Counter(c for c in expected if c[0] != 'number')
                and len(left) == len(right)
                and all(isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(left, right, strict=True)))
    if len(actual) != 1 or actual[0][0] == 'null':
        return False
    kind, value = actual[0]
    expected = row['upstream_answer']
    if row['answer_type'] == 'string':
        return value.strip() == str(expected).strip()
    if kind != 'number':
        return False
    try:
        left, right = Decimal(value), Decimal(str(expected))
        if row['answer_type'] == 'integer':
            return left == right
        digits = row['round_decimals']
        if digits is None:
            return abs(left-right) < Decimal('1e-9')
        return round(left, digits) == round(right, digits)
    except InvalidOperation:
        return False


def judge_input(row):
    """Give JEV original wording, SQL/schema, and explicit partial table evidence."""
    return dict(row, fixture_inserts=[], evidence=dict(
        populated_table_preview=row['preview'], preview_is_partial=True,
        upstream_question=row.get('question_original', row['question']),
        upstream_answer=row.get('upstream_answer', row.get('upstream_rows', []))))


def parseable(response):
    """Count one extractable MySQL query, independent of execution or policy."""
    try:
        query, _ = extract_sql(response)
        [tree] = sqlglot.parse(query, read='mysql')
        return isinstance(tree, exp.Query)
    except (ValueError, sqlglot.errors.SqlglotError):
        return False


def summarize_profiles(groups):
    """A group contributes to pass@k only if all eight rewards are available."""
    rollouts = [r for group in groups for r in group['samples']]
    greedy = [group['greedy'] for group in groups if group.get('greedy') is not None]
    greedy_scored = [r for r in greedy if r.get('reward') in (0, 1)]
    correct = [sum(r['reward'] for r in group['samples']) for group in groups
               if len(group['samples']) == 8 and all(r.get('reward') in (0, 1) for r in group['samples'])]
    hist = Counter(correct)
    mixed = sum(hist[i] for i in range(1, 8))
    return dict(generated_prompt_groups=len(groups), scored_groups=len(correct),
                sampled_completions=len(rollouts), greedy_completions=len(greedy),
                greedy_scored=len(greedy_scored),
                parseability=(sum(r['parseable'] for r in rollouts)/len(rollouts) if rollouts else None),
                greedy_parseability=(sum(r['parseable'] for r in greedy)/len(greedy) if greedy else None),
                greedy_accuracy=(sum(r['reward'] for r in greedy_scored)/len(greedy_scored) if greedy_scored else None),
                pass_at_k={str(k):sum(pass_at_k(c, 8, k) for c in correct)/len(correct) if correct else None
                           for k in (1, 4, 8)},
                mixed_groups=mixed, mixed_reward_percentage=(100*mixed/len(correct) if correct else None),
                all_correct_groups=hist[8], all_incorrect_groups=hist[0],
                histogram={str(i):hist[i] for i in range(9)})
