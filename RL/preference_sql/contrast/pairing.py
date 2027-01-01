"""Decision and serialization checks shared by selection and mining."""

from difflib import SequenceMatcher
import re

import sqlglot
from sqlglot import exp

from RL.full_cycle.plan import CAPS

SQL=re.compile(r'<sql>(.*?)</sql>',re.S)
THINK=re.compile(r'<think>(.*?)</think>',re.S)
NAME=re.compile(r"`([\w]+)`")
NUMERIC=re.compile(r"\b\d+(?:\.\d+)?\b")
TEXT_WORD=re.compile(r"[a-z]+")
COMMON_WORDS=set('a an all also am among and are as at be been between both by can case clause column columns compute computing count counting counters calculate calculating data database date dates defined each entry entries equal example existing expression field fields filtering filter find first following for form from function given get group grouping groups has have how identify in include includes including inputs into is it its join joins key known limit list look lookup make matching match measure may must name need next no number of on one only operation or order ordering out output per plan query record records relevant result results return retrieve row rows schema select selection set should single since sort specific statement sum table tables task than that the their them then there these this those through to total under unique until use used using value values want was we what where which will with within without would year years rounded rounding round decimal places average minimum maximum distinct lowest highest add remove greater smaller equal less strictly inclusive exclusive range based corresponding requested appropriate determine perform solution aggregate aggregation dataset look identify satisfy condition conditions mentioned provided specified output ensure tally whole across separately every all calculate percentage'.split())
WORD=re.compile(r"[\w]+|[^\s\w]")
CLAUSE_CUES={
    'distinct':r'\bdistinct\b|\bunique\b',
    'left':r'\bleft\s+(?:outer\s+)?join\b',
    'inner':r'\binner\s+join\b',
    'group':r'\bgroup\s+by\b',
    'having':r'\bhaving\b',
    'descending':r'\bdesc(?:ending)?\b|\bhighest\s+first\b',
    'ascending':r'\basc(?:ending)?\b|\blowest\s+first\b',
}


def query_ast(sql):
    """Parse previously native-scored SQL for comparison only."""
    nodes=sqlglot.parse(sql,read='mysql')
    if len(nodes)!=1 or not isinstance(nodes[0],exp.Query):
        raise ValueError('Expected one query in the scored completion')
    return nodes[0]


def features(tree):
    """Record only explicit SQL operations that a reasoning prefix can settle."""
    names={n.name.casefold() for n in tree.find_all(exp.Column,exp.Table)}
    literals={str(n.this).casefold() for n in tree.find_all(exp.Literal)}
    cues={n.side.lower() or n.kind.lower() or 'inner' for n in tree.find_all(exp.Join)}
    cues.update('descending' if o.args.get('desc') else 'ascending' for o in tree.find_all(exp.Ordered))
    cues.update(n.key for n in tree.find_all(exp.Distinct,exp.Group,exp.Having))
    return names,literals,cues


def compatible(reasoning, question, reference, negative):
    """Reject evidence that the shared thinking commits to the wrong decision.

    Generic task restatement can precede both SQL branches. A target-specific
    new identifier, literal, or clause named only by the wrong branch cannot.
    This gate is conservative and produces evidence for manual spot review.
    """
    reasoning=reasoning.casefold()
    question=question.casefold()
    if re.search(r'\bselect\s+.+\bfrom\b',reasoning,re.S):
        return False
    ref_names,ref_literals,ref_cues=features(reference)
    bad_names,bad_literals,bad_cues=features(negative)
    question_words=set(WORD.findall(question))
    quoted_names=set(NAME.findall(reasoning))
    if quoted_names - ref_names - question_words:
        return False
    reason_words=set(WORD.findall(reasoning))
    if (bad_names-ref_names-question_words) & reason_words:
        return False
    # Restating the goal or describing a shared operation is appropriate.
    # Reject off-topic language and a specific column proposed for the wrong
    # grouping/filter decision, even if it was not quoted as an identifier.
    content=set(TEXT_WORD.findall(reasoning))-COMMON_WORDS
    expected_text=question+' '+reference.sql(dialect='mysql').casefold()
    foreign=content-set(TEXT_WORD.findall(expected_text))
    if len(foreign)>max(2,2*len(content)//5) or any(len(word)>14 for word in foreign):
        return False
    if re.search(r'\bcase statement\b',reasoning) and not list(reference.find_all(exp.Case)):
        return False
    ref_groups={n.name.casefold() for g in reference.find_all(exp.Group) for n in g.find_all(exp.Column)}
    for decision in re.finditer(r'\bgroup(?:ing)?(?: [a-z_]+){0,4} by (?:the )?`?([a-z_][a-z_0-9]*)',reasoning):
        word=decision[1]
        if word not in ref_groups | {'region','category','class','zone','district','area','requested','each','group'}:
            return False
    allowable_numbers=set(NUMERIC.findall(question+' '+' '.join(ref_literals)))
    if set(NUMERIC.findall(reasoning))-allowable_numbers:
        return False
    for literal in bad_literals-ref_literals-{''}:
        if len(literal)>=3 and literal not in question and re.search(r'\b'+re.escape(literal)+r'\b',reasoning):
            return False
    return not any(re.search(CLAUSE_CUES[cue],reasoning)
                   for cue in bad_cues-ref_cues if cue in CLAUSE_CUES)


def repair_pair(tokenizer, case, group, answer):
    """Pair an unmodified sampled negative with verified SQL under one prefix."""
    outcomes=answer['fixture_rewards']
    reasons=answer['fixture_reasons']
    supported={None,'execution_result_mismatch'}
    if (answer['reward']!=0 or None in outcomes or 'execution_result_mismatch' not in reasons
            or any(r not in supported for r in reasons)):
        return None
    return unscored_pair(tokenizer,case,group,answer)


def unscored_pair(tokenizer,case,group,answer):
    """Pre-screen a real completion before spending native verifier calls.

    The result is only a candidate. The caller must independently establish
    that the negative is wrong and the edited chosen SQL is correct.
    """
    ids=answer['ids']
    outcomes=answer.get('fixture_rewards')
    if not ids or ids[-1]!=0 or answer['truncated'] or not answer['adherent'] or not answer['formatted']:
        return None
    text=tokenizer.decode(ids[:-1],skip_special_tokens=False)
    matches=list(SQL.finditer(text))
    if len(matches)!=1:
        return None
    match=matches[0]
    negative=match[1].strip()
    try:
        correct_ast=query_ast(case['reference_sql'])
        bad_ast=query_ast(negative)
    except (ValueError,sqlglot.errors.SqlglotError,AttributeError,RecursionError):
        return None
    # A near miss must query at least one relevant base table. SELECTs
    # without a FROM can execute in MySQL but don't teach this decision.
    tables=lambda tree:{n.name.casefold() for n in tree.find_all(exp.Table)}
    if not tables(correct_ast)&tables(bad_ast):
        return None
    correct_sql=correct_ast.sql(dialect='mysql').casefold()
    bad_sql=bad_ast.sql(dialect='mysql').casefold()
    similarity=SequenceMatcher(None,WORD.findall(correct_sql),WORD.findall(bad_sql),autojunk=False).ratio()
    if similarity<.46 or correct_sql==bad_sql:
        return None
    edge=match.start(1)+len(match[1])-len(match[1].lstrip())
    prefix=text[:edge]
    reason=THINK.search(prefix)
    budget=group['budget']
    if budget=='zero':
        if reason:
            return None
    elif reason is None or not compatible(reason[1],case['question'],correct_ast,bad_ast):
        return None
    encoded_bad=tokenizer.encode(text,add_special_tokens=False)
    if encoded_bad.ids!=ids[:-1]:
        return None
    encoded_good=tokenizer.encode(prefix+case['reference_sql']+'\n</sql>',add_special_tokens=False)
    start=lambda encoded:next(i for i,(_,stop) in enumerate(encoded.offsets) if stop>edge)
    good_start,bad_start=start(encoded_good),start(encoded_bad)
    if (encoded_good.ids[:good_start]!=ids[:bad_start] or
            len(encoded_good.ids)+1>CAPS[budget]):
        return None
    return dict(example_id=case['example_id'],budget=budget,style=case['style'],bucket=case['bucket'],
                family=case['family'],family_id=case['family_id'],prompt_ids=case['prompt_ids'] if 'prompt_variants' not in case else case['prompt_variants'][budget]['prompt_ids'],
                chosen_ids=encoded_good.ids+[0],chosen_start=good_start,chosen_sql=case['reference_sql'],
                rejected_ids=ids,rejected_start=bad_start,rejected_sql=negative,rank_source=answer['draw'],
                fixture_rewards=outcomes, similarity=similarity, sample_mode=answer.get('sample_mode','free'))
