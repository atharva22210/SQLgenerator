"""Pure prompt, SQL agreement, and unchanged-response selection rules."""
from dataclasses import asdict, dataclass
import hashlib
import json
import re

import sqlglot
from sqlglot import exp

MODEL = 'Qwen/Qwen2.5-Coder-7B-Instruct'
REVISION = 'c03e6d358207e414f1eca0bb1891e29f1db0e242'
PROMPT_VERSION = 3
GROUPS = ('low', 'medium', 'high')
STYLE_INSTRUCTIONS = {
    'low': ('Use a very brief reasoning style: aim for 1-2 concise sentences. '
            'State only the essential table, filter, and calculation needed for the answer.'),
    'medium': ('Use a moderate reasoning style: aim for 3-5 concise sentences. '
               'Explain the relevant columns, filters, joins if needed, and the grouping or calculation.'),
    'high': ('Use a detailed reasoning style: aim for 6-10 concise sentences when the task warrants it. '
             'Walk through the requested result, relevant tables and columns, joins, predicates, '
             'aggregation, grouping, and ordering as applicable. Explain meaningful edge cases. '
             'For a simple task, use fewer sentences rather than padding.'),
}


@dataclass(frozen=True)
class Config:
    """Serializable generation settings; changing any setting requires a new job.

    limit_tasks=0 selects all eligible tasks; positive limits select stable-hash
    task IDs. Budgets select original groups; NEW thresholds are chosen later.
    """
    model: str = MODEL
    revision: str = REVISION
    budgets: tuple = GROUPS
    limit_tasks: int = 0
    batch_size: int = 64
    max_model_len: int = 4096
    max_new_tokens: int = 2048
    max_num_seqs: int = 16
    seed: int = 42
    gpu_memory_utilization: float = 0.90
    agreement: str = 'mysql_results'

    def validate(self):
        """Fail before provisioning a GPU when a requested policy is unsupported."""
        if self.agreement != 'mysql_results':
            raise ValueError('Agreement must compare actual MySQL results')
        if not self.budgets or len(set(self.budgets)) != len(self.budgets) or not set(self.budgets) <= set(GROUPS):
            raise ValueError('Choose unique original groups from low,medium,high')
        if self.limit_tasks < 0 or self.batch_size < 1 or self.max_num_seqs < 1:
            raise ValueError('Invalid task limit or batch/concurrency setting')
        if not 64 <= self.max_new_tokens < self.max_model_len or not 0 < self.gpu_memory_utilization < 1:
            raise ValueError('Invalid context, output limit, or GPU utilization')
        if not re.fullmatch('[0-9a-f]{40}', self.revision):
            raise ValueError('Pin the teacher to a full model commit SHA')
        return self

    def to_dict(self):
        return asdict(self)


def fingerprint(value):
    """Stable configuration/content identity, independent of Python hash seeds."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def student_user(row, budget=None, ceilings=None):
    """Reuse the saved schema/question, adding NEW budget limits only at export.

    Deliberately ignore old SQL, old reasoning, sql_explanation, INSERT fixture
    data, domain labels, database IDs, and split metadata as teacher evidence.
    The schema column is the saved CREATE-only student schema.
    """
    body = f"Schema:\n{row['schema']}\n\nQuestion:\n{row['question']}"
    if budget is None:
        return body
    return f'Thinking budget: {budget} (at most {ceilings[budget]} reasoning tokens).\n\n' + body


def teacher_messages(row):
    """Add format instructions to the same user input, without giving the answer.

    Qwen's own chat template wraps this teacher request. Those chat delimiters
    and these extra instructions never become part of the student's prompt.
    The original group selects a qualitative length/style instruction, not a
    fixed numeric token ceiling. The user chooses NEW token thresholds after
    measuring actual lengths. This system prompt is teacher-only and is never
    saved as a system turn in the student's user/assistant conversations.
    """
    shape = '<think>\nYour task-specific reasoning\n</think>\n<sql>\nYour MySQL query\n</sql>'
    instructions = (
        'Solve the question using only the supplied schema. '
        'Use MySQL 8.4. Return one read-only SELECT query (WITH/UNION are allowed). '
        'Return the complete response in exactly the following format, without Markdown fences, '
        'extra commentary, or sql_explanation. Generate reasoning and SQL together; '
        'do not invent missing columns, tables, or facts. '
        'Do not repeat yourself, pad the explanation, or invent unnecessary steps. '
        'Do not add a budget tag; budget categories will be assigned later.\n' + shape)
    return [dict(role='system',content=instructions+'\n\n'+STYLE_INSTRUCTIONS[row['budget']]),
            dict(role='user',content=student_user(row))]


def canonical_sql(query):
    """Canonicalize one read-only MySQL AST without unsafe semantic rewrites.

    Keyword case, spacing, comments and trailing semicolons do not matter.
    Literal case/value, identifiers, join order, ORDER BY and LIMIT DO matter.
    This function guards/extracts SQL; it is NOT the agreement test. Agreement
    executes both queries on MySQL. That test can match two empty wrong answers.
    """
    if not isinstance(query, str) or re.search(r'/\*\s*[!+]', query):
        raise ValueError('invalid_or_executable_comment')
    try:
        nodes = [n for n in sqlglot.parse(query, read='mysql') if n is not None]
    except sqlglot.errors.SqlglotError as error:
        raise ValueError('mysql_parse_error') from error
    if len(nodes) != 1 or not isinstance(nodes[0], exp.Query):
        raise ValueError('expected_one_readonly_query')
    node = nodes[0]
    if any(node.find(t) for t in (exp.Into, exp.Lock, exp.DML, exp.DDL, exp.Command)):
        raise ValueError('side_effecting_sql')
    for function in node.find_all(exp.Func):
        name = function.name.upper() if isinstance(function, exp.Anonymous) else function.sql_name()
        if name in {'SLEEP', 'BENCHMARK', 'LOAD_FILE', 'GET_LOCK', 'RELEASE_LOCK'}:
            raise ValueError('unsafe_query_function')
    return node.sql(dialect='mysql', comments=False, pretty=False)


def parse_response(text):
    """Extract metadata only; never reconstruct, fix, or strip the stored target."""
    pattern = r'\s*<think>(?P<reasoning>.*?)</think>\s*<sql>(?P<sql>.*?)</sql>\s*'
    match = re.fullmatch(pattern, text, re.DOTALL)
    if not match:
        raise ValueError('response_format')
    reasoning = match.group('reasoning').strip()
    query = match.group('sql').strip()
    if not reasoning:
        raise ValueError('empty_reasoning')
    if any(tag in reasoning for tag in ('<think>', '</think>', '<sql>', '</sql>')):
        raise ValueError('nested_response_tags')
    return reasoning, query, canonical_sql(query)


def select_response(row, generated, comparison=None):
    """Return an auditable decision and optional exact student messages.

    ALL training groups use the new teacher target without reference agreement.
    ALL validation groups must match the original MySQL results. This split-level
    rule stays fixed when new length thresholds are chosen. All raw outputs remain
    in the journal. Parsing is not compilation or semantic review.
    """
    decision = dict(example_id=row['example_id'], source_id=row['source_id'], split=row['split'],
                    original_group=row['budget'], domain=row['domain'], complexity=row['sql_complexity'],
                    retained=False, agreement=None, reason='',
                    teacher_sql=None, original_sql=row['sql'])
    required = row['split'] == 'val'
    decision['agreement_required'] = required
    if generated.get('finish_reason') != 'stop':
        decision['reason'] = generated.get('error') or 'incomplete_generation'
        return decision, None
    try:
        text = generated['text']
        reasoning, query, _ = parse_response(text)
        decision['teacher_sql'] = query
        if row['split'] not in ('train', 'val') or row['budget'] not in GROUPS:
            raise ValueError('unexpected_split_or_original_group')
        if required:
            if comparison is None or comparison.get('status') != 'compared':
                raise ValueError('comparison_missing' if comparison is None else comparison['status'])
            decision['agreement'] = comparison['equal']
            decision['comparison'] = comparison
            if not decision['agreement']:
                raise ValueError('mysql_result_disagreement')
        messages = [dict(role='user', content=student_user(row)), dict(role='assistant', content=text)]
        decision.update(retained=True, reason='accepted')
        return decision, messages
    except ValueError as error:
        decision['reason'] = str(error)
        return decision, None
