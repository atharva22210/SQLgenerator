"""Existing schema-only BM25 and RAG DDL rendering, with isolated oracle labels."""
from pathlib import Path
from RL.baseline_goldilocks.common import RUN, TOKENIZER, CHECKPOINT, volume, write_json, verifier

SOURCE = RUN.parent/'sft-serialization-paired50-20261228-v1'
OUT = RUN.parent/'oracle-rag-screen50-20261228-v1'


def documents(schema):
    """Adapt approved DDL to the existing retriever's document contract."""
    import hashlib
    from rag.common.prepare_data import extract_schema,render_document
    docs=extract_schema(dict(db_name='dbpt000000000000xtrain000000',sql_context=schema,
        domain='',domain_description='',context_sha256=hashlib.sha256(schema.encode()).hexdigest()))
    for doc in docs:doc['text']=render_document(doc)
    return docs


def retrieve(docs, question):
    """No reference argument: rank only schema names/columns against the question."""
    from rag.bm25 import BM25Index
    result=BM25Index(docs).search(question,k=min(2,len(docs)))
    names={r['table'].casefold() for r in result['results']}
    fallback=not names
    selected=[d for d in docs if fallback or d['table'].casefold() in names]
    return selected,dict(method='existing_bm25_top2',fallback_full_schema=fallback,
                         selected_tables=[d['table'] for d in selected],search=result)


def render(docs):
    """Reuse RAG's unqualified, quoted CREATE renderer; keep all selected columns."""
    from rag.hybrid_columns.selection import render_schema_sql
    return ';\n'.join(render_schema_sql(d) for d in docs)+';'
