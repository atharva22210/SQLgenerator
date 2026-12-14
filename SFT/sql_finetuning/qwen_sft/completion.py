"""Score saved SFT completions independently of GPU generation."""
import re

from pretraining_experiments.sft_data_analysis.messages import BUDGET_CAPS

BUDGET = re.compile(r'<budget>(zero|low|medium|high)</budget>\s*')
THINK = re.compile(r'<think>(.*?)</think>\s*', re.DOTALL)
THINK_TAG = re.compile(r'</?think\b', re.IGNORECASE)
SQL = re.compile(r'<sql>(.*?)</sql>', re.DOTALL)
BARE_SQL = re.compile(r'(?:SELECT|WITH)\b', re.IGNORECASE)


def score_completion(text, budget, kind, stop_reason, tokenizer, *, budget_caps=None):
    """Score one decoded assistant completion with its requested budget and kind.

    kind is sql or abstention. stop_reason is eos or a generation limit reason.
    Retokenize thinking content without tags or added special tokens. A ceiling
    violation can coexist with valid response structure. Extract SQL separately
    so a missing budget tag alone cannot turn a correct query into a SQL error.
    """
    cap = (BUDGET_CAPS if budget_caps is None else budget_caps)[budget]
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
