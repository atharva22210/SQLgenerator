"""Annotate weighted positions with SQL lexical roles for diagnostics."""

from difflib import SequenceMatcher

from sqlglot.errors import SqlglotError

from RL.preference_sql.contrast.pairing import SQL
from RL.preference_sql.localized.pairs import MYSQL, common_prefix


def annotate(row,tokenizer):
    """Map actual rejected token offsets to roles, preserving source IDs."""
    answer=row['rejected_ids']
    chosen=row['chosen_ids']
    text=tokenizer.decode(answer[:-1],skip_special_tokens=False)
    encoded=tokenizer.encode(text,add_special_tokens=False)
    width=len(answer)
    roles={}
    split=common_prefix(answer,chosen)
    roles['identical_context_prefix']=list(range(split))
    matcher=SequenceMatcher(None,answer[split:],chosen[split:],autojunk=False)
    roles['shared_after_difference']=[split+i+off for i,j,n in matcher.get_matching_blocks() for off in range(n)]
    changed={i for i in range(split,width)}-set(roles['shared_after_difference'])
    roles['edited']=sorted(changed)
    roles['eos']=[width-1]
    match=SQL.search(text)
    if match and encoded.ids==answer[:-1]:
        try:
            tokens=MYSQL.tokenize(match[1])
        except SqlglotError:
            tokens=[]
        role='syntax'
        predicate=False
        for i,atom in enumerate(tokens):
            name=atom.token_type.name
            if name in ('WHERE','HAVING','ON'):
                predicate=True
            elif name in ('GROUP_BY','ORDER_BY','LIMIT','FROM','JOIN'):
                predicate=False
            if name in ('VAR','IDENTIFIER'):
                role=('expressions' if i+1<len(tokens) and tokens[i+1].token_type.name=='L_PAREN' else 'identifiers')
            elif name in ('STRING','NUMBER','NULL','TRUE','FALSE'):
                role='predicate_values' if predicate else 'expressions'
            else:
                role='syntax'
            a,b=match.start(1)+atom.start,match.start(1)+atom.end+1
            roles.setdefault(role,[]).extend(j for j,(x,y) in enumerate(encoded.offsets) if x<b and y>a)
    return dict(row,token_roles={k:sorted(set(v)) for k,v in roles.items()})
