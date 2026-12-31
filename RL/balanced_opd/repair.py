"""Give the frozen teacher a checked plan before the student's on-policy SQL."""
import re

from sqlglot import exp, parse_one

from .dataset import user_messages, prompt_ids


def scoped_schema(row):
    """Keep referenced columns in the existing synthetic DDL formatting."""
    tree=parse_one(row['reference_sql'],read='mysql')
    used={column.name.casefold() for column in tree.find_all(exp.Column)}
    definitions=[]
    for ddl in row['mysql_schema'].splitlines():
        header,columns=ddl.split(' (',1)
        columns=columns.removesuffix(');').split(', ')
        selected=[column for column in columns if column.split()[0].casefold() in used]
        if not selected:
            raise ValueError(f"Verified SQL did not ground any columns in {header}")
        definitions.append(header+' ('+', '.join(selected)+');')
    return '\n'.join(definitions)


def verified_assistant_context(row, tokenizer, scoped):
    """Render the original budget and a verified plan attached to the teacher only."""
    schema=scoped_schema(row) if scoped else row['mysql_schema']
    messages=user_messages(dict(row,prompt_schema=schema),row['budget'])
    prefix=prompt_ids(tokenizer,messages)
    budget=row['budget']
    suffix=f'<budget>{budget}</budget>\n'
    if budget!='zero':
        readable=re.sub(r'\s+', ' ',row['reference_sql']).strip()
        # The answer is already verified. Put it inside a normal assistant
        # reasoning block so the next SQL token follows a grounded plan.
        suffix+=f'<think>\nUse the verified MySQL statement below.\n{readable};\n</think>\n'
    else:
        # The zero-budget teacher still gets the same verified information
        # without introducing a forbidden thinking block.
        messages[0]['content']+='\n\nVerified MySQL answer:\n'+row['reference_sql']
        prefix=prompt_ids(tokenizer,messages)
    suffix+='<sql>'
    return prefix+tokenizer.encode(suffix,add_special_tokens=False)
