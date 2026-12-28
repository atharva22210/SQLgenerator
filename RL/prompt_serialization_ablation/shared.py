"""Semantic invariants for original versus SFT-serialized prompt views."""
from pathlib import Path
from RL.baseline_goldilocks.common import RUN, volume, write_json, CHECKPOINT, TOKENIZER, DATA, verifier

OUT = RUN.parent/'sft-serialization-paired50-20261228-v1'
ARCHIVE = Path('/vol/sft/evaluations/qwen-filtered-high-token-share-8m-20261215-v1-d2-frozen-panel-baseline')


def canonical_creates(text):
    """Compare every CREATE, including types, keys, constraints and qualifiers."""
    import sqlglot
    from sqlglot import exp
    return [n.sql(dialect='mysql', comments=False) for n in sqlglot.parse(text, read='mysql')
            if isinstance(n, exp.Create)]


def render_pair(row, tokenizer):
    """Use existing production SFT functions verbatim; never rename identifiers.

    SQL is supplied only to build the discarded assistant target. Prompt IDs
    include only the user message and final Assistant header, just as in SFT.
    """
    from pretraining_experiments.sft_data_analysis.analyze import schema_only
    from pretraining_experiments.sft_data_analysis.messages import sql_messages
    from pretraining_experiments.sft_data_analysis.tokenize import prompt_ids
    schema = schema_only(row['mysql_schema'])
    if canonical_creates(schema) != canonical_creates(row['mysql_schema']):
        raise ValueError('SFT serialization changed semantic CREATE definitions')
    def encode(value):
        messages = sql_messages(dict(budget='zero', schema=value, question=row['question'],
                                    reasoning='', sql=row['reference_sql']))
        return prompt_ids(tokenizer, messages[:-1])
    return dict(original_reconstructed_ids=encode(row['mysql_schema']),
                sft_prompt_ids=encode(schema), sft_schema=schema)
