"""Shared conversation format for SQL answers and schema-grounded abstentions."""

BUDGET_CAPS = {'zero': 0, 'low': 400, 'medium': 450, 'high': 1024}


def budget_request(budget):
    """Return the same visible budget instruction for SQL and ordinary chat."""
    if budget not in BUDGET_CAPS:
        raise ValueError('Unknown thinking budget')
    return ('Thinking budget: zero (no thinking block).' if budget == 'zero' else
            f'Thinking budget: {budget} (at most {BUDGET_CAPS[budget]} reasoning tokens).')


def format_messages(*, budget, schema, question, reasoning, answer):
    """Return two role/content messages for one complete supervised example.

    budget selects the requested reasoning ceiling; schema/question are visible
    user inputs. reasoning contains explanation text without tags. answer is
    either a wrapped SQL block or a plain clarification. The assistant target
    contains reasoning inside <think>, then the final answer after </think>.
    zero omits the thinking block. No system instruction or metadata is inserted.
    The trainer should supervise the assistant message, not the user message.
    """
    if budget not in BUDGET_CAPS:
        raise ValueError('Unknown thinking budget')
    if (budget == 'zero') != (not reasoning):
        raise ValueError('Zero requires no reasoning; other budgets require an explanation')
    request = budget_request(budget)
    user = request + f'\n\nSchema:\n{schema}\n\nQuestion:\n{question}'
    target = f'<budget>{budget}</budget>\n'
    if reasoning:
        target += '<think>\n' + reasoning + '\n</think>\n'
    target += answer
    return [dict(role='user', content=user), dict(role='assistant', content=target)]


def sql_messages(record):
    """Render stored SQL columns as a conversation without rewriting their text.

    Input columns are budget, schema, question, reasoning and sql. Other source
    columns are provenance, not model inputs. sql_explanation stays excluded.
    """
    return format_messages(budget=record['budget'], schema=record['schema'],
                           question=record['question'], reasoning=record['reasoning'],
                           answer='<sql>\n' + record['sql'] + '\n</sql>')


def chat_messages(messages):
    """Preserve complete chat turns, adding zero-budget format without thoughts.

    Callers exclude system-containing conversations rather than delete needed
    context. Ordinary chat has no schema or SQL wrapper; it uses the same role
    headers and budget markers as the SQL/abstention conversations.
    """
    result = []
    for message in messages:
        role, content = message['role'], message['content']
        if role not in ('user', 'assistant'):
            raise ValueError('Chat must contain user/assistant turns only')
        prefix = budget_request('zero') + '\n\n' if role == 'user' else '<budget>zero</budget>\n'
        result.append(dict(role=role, content=prefix + content))
    return result
