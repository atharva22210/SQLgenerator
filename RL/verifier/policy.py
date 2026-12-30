"""Pure SQL policy and typed, duplicate-aware result comparison."""
from collections import Counter
import re
import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from data.ingest_mysql_benchmarks import statements
from SFT.sql_finetuning.qwen_sft.completion import SQL, BARE_SQL, BUDGET, THINK
from pretraining_experiments.qwen_sql_teacher.execution import cell_key


class UnsafeSQL(ValueError):
    pass


class UnsupportedReference(ValueError):
    pass


DENIED = {'SLEEP','BENCHMARK','GET_LOCK','RELEASE_LOCK','RELEASE_ALL_LOCKS','LOAD_FILE',
          'MASTER_POS_WAIT','SOURCE_POS_WAIT','WAIT_FOR_EXECUTED_GTID_SET', 'SYS_EXEC','SYS_EVAL'}
VOLATILE = {'RAND','RANDOM','UUID','UUID_SHORT','NOW','SYSDATE','CURRENT_TIMESTAMP','CURRENT_DATE',
            'CURRENT_TIME','CURDATE','CURTIME','UTC_TIMESTAMP','UTC_DATE','UTC_TIME','CONNECTION_ID',
            'LAST_INSERT_ID','FOUND_ROWS','ROW_COUNT','DATABASE','CURRENT_USER','USER','VERSION'}
# Most normal MySQL functions have dedicated SQLGlot nodes. Unknown names could
# denote stored functions or UDFs; the isolated server installs none, and callers
# additionally need a narrowly enumerated built-in here.
SAFE_ANONYMOUS = {'REGEXP_LIKE','REGEXP_REPLACE','REGEXP_SUBSTR','REGEXP_INSTR','JSON_UNQUOTE',
                  'JSON_EXTRACT','JSON_LENGTH','JSON_CONTAINS','JSON_VALID','JSON_OBJECT',
                  'JSON_ARRAY','JSON_ARRAYAGG','JSON_OBJECTAGG','GROUP_CONCAT','IFNULL',
                  'STR_TO_DATE','DATE_FORMAT','TIMESTAMPDIFF','DATEDIFF','CONVERT_TZ',
                  'SUBSTRING_INDEX','FORMAT','FIELD','FIND_IN_SET','CHAR_LENGTH','DAYOFWEEK',
                  'WEEKDAY','WEEK','YEARWEEK','QUARTER','MONTHNAME','DAYNAME','LOG10','LOG2'}


def extract_sql(response):
    """Use the SFT tag/bare-query conventions; format is diagnostic, not reward.

    Exactly one final SQL block is accepted. Complete leading budget/thinking
    blocks are removed, so SQL-like text inside thinking cannot become an answer.
    """
    if not isinstance(response,str) or len(response)>131072:
        raise UnsafeSQL('missing_or_oversized_response')
    body=response.strip().removesuffix('<|eos|>').strip()
    marker=BUDGET.match(body)
    if marker:body=body[marker.end():]
    thought=THINK.match(body)
    if thought:body=body[thought.end():]
    matches=list(SQL.finditer(body))
    if len(matches)==1:
        query=matches[0].group(1).strip()
        outside=body[:matches[0].start()]+body[matches[0].end():]
        if re.search(r'</?(?:sql|think)\b',outside,re.I):raise UnsafeSQL('ambiguous_response_tags')
        structure=(bool(marker) and bool(SQL.fullmatch(body)) and
            ((marker[1]=='zero' and thought is None) or
             (marker[1]!='zero' and thought is not None and bool(thought[1].strip()))))
        return query,structure
    if not matches and BARE_SQL.match(body):return body,False
    raise UnsafeSQL('missing_or_multiple_final_sql')


def rewrite_database(text,target):
    """Replace only parsed database-identifier byte offsets; never transpile SQL."""
    node=sqlglot.parse_one(text,read='mysql');spans=set()
    for cls in (exp.Table,exp.Column):
        for item in node.find_all(cls):
            identifier=item.args.get('db')
            if identifier is not None:
                if 'start' not in identifier.meta or 'end' not in identifier.meta:
                    raise UnsafeSQL('database_identifier_without_offsets')
                spans.add((identifier.meta['start'],identifier.meta['end']))
    for start,end in sorted(spans,reverse=True):text=text[:start]+'`'+target+'`'+text[end+1:]
    return text


def _missing_date_argument(sql):
    """Confirm a malformed MySQL date function after a SQLGlot builder crash.

    SQLGlot can return None for DATE_ADD or DATE_SUB with fewer than two
    arguments. Check tokens so a comma inside CONCAT or a quoted string does
    not count as the separator between the date and the interval.
    """
    tokens = sqlglot.Dialect.get_or_raise("mysql").tokenize(sql)
    stack = []
    for i, token in enumerate(tokens):
        kind = token.token_type.name
        if kind == "L_PAREN":
            fn = tokens[i-1] if i else None
            date_call = (fn is not None and fn.token_type.name == "VAR"
                         and fn.text.upper() in {"DATE_ADD", "DATE_SUB"}
                         and (i < 2 or tokens[i-2].token_type.name != "DOT"))
            stack.append(date_call)
        elif kind == "COMMA" and stack:
            stack[-1] = False
        elif kind == "R_PAREN" and stack and stack.pop():
            return True
    return False


def guard(sql,allowed_database=''):
    """AST prefilter; scoped server privileges remain the independent boundary."""
    if len(sql)>65536:raise UnsafeSQL('query_too_large')
    try:parts=statements(sql)
    except AttributeError as error:
        if (str(error) == "'NoneType' object has no attribute 'error_messages'"
                and _missing_date_argument(sql)):
            raise UnsafeSQL('missing_date_interval') from None
        raise
    except RecursionError:raise UnsafeSQL('sql_parser_recursion_limit') from None
    except SqlglotError:raise
    except ValueError as exc:raise UnsafeSQL(str(exc)) from None
    if len(parts)!=1:raise UnsafeSQL('expected_one_query')
    try:node=sqlglot.parse_one(parts[0],read='mysql')
    except RecursionError:raise UnsafeSQL('sql_parser_recursion_limit') from None
    if not isinstance(node,exp.Query):raise UnsafeSQL('not_readonly_query')
    for item in node.walk():
        if isinstance(item,(exp.DML,exp.DDL,exp.Command,exp.Into,exp.Lock,exp.Parameter,exp.Placeholder)):
            raise UnsafeSQL('unsafe_statement_or_clause')
        if type(item).__name__ in {'Hint','SessionParameter','PropertyEQ','UserDefinedFunction'}:
            raise UnsafeSQL('unsafe_hint_variable_or_function')
        if isinstance(item,(exp.Table,exp.Column)):
            if item.catalog or (item.db and item.db.casefold()!=allowed_database.casefold()):
                raise UnsafeSQL('unauthorized_database_reference')
        if isinstance(item,exp.Func):
            name=(item.name if isinstance(item,exp.Anonymous) else item.sql_name()).upper()
            if name in DENIED:raise UnsafeSQL('dangerous_function')
            if name in VOLATILE:raise UnsupportedReference('nondeterministic_or_session_dependent_query')
            if isinstance(item,exp.Anonymous) and name not in SAFE_ANONYMOUS:
                raise UnsafeSQL('unknown_function')
    return node


_ORDER_REQUEST = re.compile(
    r'\b(?:order(?:ed|ing)?\s+(?:by|from)|order\s+(?:the\s+)?(?:rows|results|output|list)|'
    r'order\s+of|sort(?:ed|ing)?\s+(?:by|the|results|rows|output)|rank(?:ed|ing|s)?|'
    r'asc(?:ending)?|desc(?:ending)?|alphabetical(?:ly)?|(?:increasing|decreasing)\s+order|'
    r'chronological(?:ly)?|top|bottom|highest|lowest|largest|smallest|'
    r'earliest|latest|most\s+recent|(?:first|last)\s+(?:rows?|results?|entries|records?))\b',
    re.IGNORECASE,
)


def requires_result_order(node, question):
    """Use the question's requested order and preserve ordered row selection.

    A reference may add ORDER BY city to display an otherwise unordered count
    by city. Compare that answer as a multiset. A sorted list or a query using
    LIMIT/OFFSET keeps the reference's ordering rules. Legacy records without
    question text keep their SQL-based behavior.
    """
    while isinstance(node,exp.Subquery):node=node.this
    if not node.args.get('order'):
        return False
    if node.args.get('limit') or node.args.get('offset'):
        return True
    if not isinstance(question,str) or not question.strip():
        return True
    return bool(_ORDER_REQUEST.search(question))


def typed_row(row):
    return tuple(cell_key(value) for value in row)


def order_indices(node,result):
    """Resolve outer ordering to returned positions; hidden keys are unsupported.

    Within equal ordering keys, SQL permits any row order. Keeping those groups
    as multisets avoids penalizing an equivalent query for a different tie order.
    """
    while isinstance(node,exp.Subquery):node=node.this
    clause=node.args.get('order')
    if not clause:return None
    names=result.get('column_names',[]);positions=[]
    projections=list(node.selects)
    for term in clause.expressions:
        key=term.this;index=None
        if isinstance(key,exp.Literal) and key.is_int:
            index=int(key.this)-1
        else:
            matches=[i for i,p in enumerate(projections)
                if p.unalias().sql(dialect='mysql').casefold()==key.sql(dialect='mysql').casefold()]
            if not matches and isinstance(key,exp.Column):
                matches=[i for i,name in enumerate(names) if name.casefold()==key.name.casefold()]
            if len(matches)==1:index=matches[0]
        if index is None or not 0<=index<result['columns']:
            raise UnsupportedReference('outer_order_key_not_returned')
        positions.append(index)
    if node.args.get('limit') and set(positions)!=set(range(result['columns'])):
        # Without a uniqueness proof or extra boundary rows, a tied LIMIT can
        # choose different answers. Fail closed rather than reward a fixed tie.
        raise UnsupportedReference('limit_order_tie_uniqueness_unproven')
    return positions


def equal(left,right,require_order,positions=None):
    """Column positions matter; aliases do not. Empty outputs retain width."""
    if left['columns']!=right['columns']:return False
    freeze=lambda rows:[tuple(tuple(cell) for cell in row) for row in rows]
    a,b=freeze(left['rows']),freeze(right['rows'])
    if not require_order:return Counter(a)==Counter(b)
    if positions is None:return a==b
    if len(a)!=len(b):return False
    from itertools import groupby
    offset=0
    for _,group in groupby(a,key=lambda row:tuple(row[i] for i in positions)):
        group=list(group);end=offset+len(group)
        if Counter(group)!=Counter(b[offset:end]):return False
        offset=end
    return True
