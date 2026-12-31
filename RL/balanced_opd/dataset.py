"""Prompt serialization and disjointness checks for SQL practice data."""

import json

from tokenizers import Tokenizer

from pretraining_experiments.sft_data_analysis.tokenize import prompt_ids
from RL.external_source_profile.final_business.export import templates
from RL.full_cycle.plan import BUDGETS
from RL.gretel_rl_final.selection import normalize

REASONING_CAPS = dict(zero=0, low=55, medium=79, high=512)


class Encoder:
    def __init__(self, path):
        self.tokenizer = Tokenizer.from_file(str(path))
        self.eos_token_id=self.tokenizer.token_to_id('<|endoftext|>')

    def encode(self, text, *, add_special_tokens=False):
        return self.tokenizer.encode(text,add_special_tokens=add_special_tokens).ids


def literal(value):
    return "'" + str(value).replace("'", "''") + "'" if isinstance(value,str) else str(value)


def jsonl(path):
    return list(map(json.loads,path.read_text().splitlines()))


def audit(rows, forbidden, encoder):
    """Forbid identity, normalized text, literal-masked templates and token overlap."""
    keys={r.get('example_id') for r in forbidden}
    texts={normalize(r['question']) for r in forbidden}
    questions,queries=map(set,zip(*(templates(r) for r in forbidden)))
    tokens={tuple(p['prompt_ids']) for r in forbidden for p in r.get('prompt_variants',{}).values()}
    for row in rows:
        question,query=templates(row)
        if (row['example_id'] in keys or normalize(row['question']) in texts or question in questions
                or query in queries or tuple(row['prompt_ids']) in tokens):
            raise ValueError(f"Distillation overlaps a reserved RL row: {row['example_id']}")
        for budget in BUDGETS:
            if tuple(prompt_ids(encoder,user_messages(row,budget))) in tokens:
                raise ValueError(f"Budget variant overlaps RL: {row['example_id']}")


def user_messages(row,budget):
    cap=REASONING_CAPS[budget]
    request=('Thinking budget: zero (no thinking block).' if budget=='zero' else
             f'Thinking budget: {budget} (at most {cap} reasoning tokens).')
    schema=row.get('prompt_schema',row['mysql_schema'])
    return [dict(role='user',content=f'{request}\n\nSchema:\n{schema}\n\nQuestion:\n{row["question"]}')]

def demo_teacher_prompt(row, original):
    """Supply a verified SQL turn, then ask the identical question in SFT format."""
    demonstration=dict(role='assistant',content=(
        '<budget>zero</budget>\n<sql>\n'+row['reference_sql']+'\n</sql>'))
    return user_messages(row,'zero')+[demonstration]+original
