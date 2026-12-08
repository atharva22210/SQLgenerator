"""CPU-only token accounting; preserve supplied traces and propose, not set, tiers."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sqlglot
from transformers import AutoTokenizer

from data.prepare_pretrain_data import tokenizer_fingerprint

TOKENIZER_SHA256 = '05b8bb66ea18f8328e785424de06fd6653c9147a7dbe686a4dd1627e224e85a1'
CONTEXT = 4096


def load_tokenizer(directory):
    """Load the exact final-model 32K tokenizer; reject a different vocabulary."""
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    if len(tokenizer) != 32768 or tokenizer_fingerprint(tokenizer) != TOKENIZER_SHA256:
        raise ValueError('SFT analysis requires the final pretrained tokenizer')
    return tokenizer


def reasoning_text(value):
    """Render supplied JSON reasoning_steps as lines, without rewriting steps.

    This excludes JSON keys/brackets from the model's reasoning text. Missing
    traces return None; malformed structured traces raise rather than silently
    training on a JSON error or replacing it with sql_explanation.
    """
    if value is None:
        return None
    if isinstance(value, str):
        value = json.loads(value)
    steps = value.get('reasoning_steps') if isinstance(value, dict) else None
    if not isinstance(steps, list) or not steps or any(not isinstance(s, str) or not s.strip() for s in steps):
        raise ValueError('Expected nonempty string reasoning_steps')
    return '\n'.join(steps)


def schema_only(context):
    """Retain CREATE definitions for input; INSERT fixture values remain source data."""
    statements = sqlglot.parse(context, read='mysql')
    creates = [s.sql(dialect='mysql') for s in statements if isinstance(s, sqlglot.exp.Create)]
    if not creates:
        raise ValueError('A candidate must contain at least one CREATE definition')
    return ';\n'.join(creates) + ';'


def describe(values):
    """Summarize measured lengths; quantiles use NumPy's linear interpolation."""
    if not values:
        return {'count': 0}
    a = np.asarray(values, dtype=np.int64)
    return dict(count=len(values), min=int(a.min()), max=int(a.max()),
                mean=float(a.mean()), total=int(a.sum()),
                **{f'p{p:g}': float(np.percentile(a, p)) for p in (1, 5, 10, 25, 33.333, 50, 66.667, 75, 90, 95, 99)})


def proposed_tiers(lengths, low, medium):
    """Count positive traces in <=low, (low,medium], >medium; zero is separate."""
    if not lengths or not 0 < low < medium or any(n <= 0 for n in lengths):
        raise ValueError('Positive ordered cutoffs and nonempty traces are required')
    counts = [sum(n <= low for n in lengths), sum(low < n <= medium for n in lengths),
              sum(n > medium for n in lengths)]
    return dict(low_max=low, medium_max=medium,
                counts=dict(zip(('low', 'medium', 'high'), counts)),
                percentages=dict(zip(('low', 'medium', 'high'), [100 * c / len(lengths) for c in counts])))


def analyze_sql(source, tokenizer_directory, output):
    """Tokenize both response modes, saving per-task IDs and length distributions.

    source is the joined, historically MySQL-executed candidate Parquet. output
    is a new directory. Token IDs use no added BOS, padding or truncation.
    Trace counts exclude structural tags; targets include tags plus one EOS.
    The prompt is a provisional schema/question template without a budget tag.
    Its context-fit counts are therefore provisional, not final SFT packing.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    tokenizer = load_tokenizer(tokenizer_directory)
    counters = dict(rows=0, missing_traces=0, malformed_traces=0,
                    direct_fits_4096=0, reasoning_fits_4096=0)
    lengths = {k: [] for k in ('reasoning', 'question', 'schema', 'sql', 'prompt', 'direct_target',
                              'reasoning_target', 'direct_total', 'reasoning_total')}
    failures = []
    writer = None
    try:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=128):
            records = batch.to_pylist()
            rendered = []
            for row in records:
                trace = None
                status = 'missing'
                if row['reasoning_trace'] is not None:
                    try:
                        trace = reasoning_text(row['reasoning_trace'])
                        status = 'decoded'
                    except (ValueError, TypeError):
                        status = 'malformed'
                        failures.append(row['id'])
                schema = schema_only(row['sql_context'])
                prompt = f"Dialect: MySQL\n\nSchema:\n{schema}\n\nQuestion:\n{row['sql_prompt']}\n\nAssistant:\n"
                direct = f"<sql>\n{row['sql']}\n</sql>"
                target = f"<think>\n{trace}\n</think>\n{direct}" if trace is not None else ''
                rendered.append((row, trace, status, schema, prompt, direct, target))
            texts = [text for row, trace, status, schema, prompt, direct, target in rendered
                     for text in (trace or '', row['sql_prompt'], schema, row['sql'], prompt, direct, target)]
            encoded = tokenizer(texts, add_special_tokens=False, padding=False, truncation=False,
                                return_attention_mask=False, return_token_type_ids=False, verbose=False)['input_ids']
            saved = []
            for i, (row, trace, status, schema, prompt, direct, target) in enumerate(rendered):
                reason_ids, q_ids, schema_ids, sql_ids, prompt_ids, direct_ids, target_ids = encoded[i*7:i*7+7]
                direct_ids = direct_ids + [tokenizer.eos_token_id]
                target_ids = target_ids + [tokenizer.eos_token_id] if trace is not None else None
                size = dict(question=len(q_ids), schema=len(schema_ids), sql=len(sql_ids),
                            prompt=len(prompt_ids), direct_target=len(direct_ids),
                            direct_total=len(prompt_ids) + len(direct_ids))
                if trace is not None:
                    size.update(reasoning=len(reason_ids), reasoning_target=len(target_ids),
                                reasoning_total=len(prompt_ids) + len(target_ids))
                for k, value in size.items():
                    lengths[k].append(value)
                counters['rows'] += 1
                counters['missing_traces'] += status == 'missing'
                counters['malformed_traces'] += status == 'malformed'
                counters['direct_fits_4096'] += size['direct_total'] <= CONTEXT
                counters['reasoning_fits_4096'] += trace is not None and size['reasoning_total'] <= CONTEXT
                saved.append(dict(source_id=row['id'], context_sha256=row['context_sha256'],
                                  reasoning_parse_status=status, prompt_ids=prompt_ids,
                                  reasoning_ids=reason_ids if trace is not None else None,
                                  direct_target_ids=direct_ids, reasoning_target_ids=target_ids,
                                  **{k+'_tokens': size.get(k) for k in lengths}))
            table = pa.Table.from_pylist(saved)
            if writer is None:
                # Fix nullable columns even if a later batch is entirely missing traces.
                writer = pq.ParquetWriter(output / 'sql-tokenized.parquet', table.schema, compression='zstd')
            writer.write_table(table.cast(writer.schema))
            if counters['rows'] % 4096 == 0:
                print(json.dumps(counters), flush=True)
    finally:
        if writer is not None:
            writer.close()
    reason = lengths['reasoning']
    if not reason:
        raise ValueError('No valid supplied reasoning traces are available for threshold analysis')
    balanced = [max(64, 64 * round(float(np.percentile(reason, p)) / 64)) for p in (33.333, 66.667)]
    proposals = sorted({(395, 455), (400, 450), (400, 480), (384, 512),
                        (512, 768), (512, 1024), (640, 896), tuple(balanced)})
    proposals = [proposed_tiers(reason, lo, hi) for lo, hi in proposals if lo < hi]
    report = dict(tokenizer_sha256=TOKENIZER_SHA256, vocabulary_size=len(tokenizer),
                  counters=counters, malformed_trace_source_ids=failures,
                  lengths={k: describe(v) for k, v in lengths.items()},
                  histogram={f'{lo+1}-{hi}': sum(lo < n <= hi for n in reason)
                             for lo, hi in zip((0, 256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 2048),
                                               (256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 2048, max(4096, max(reason))))},
                  proposals=proposals, proposal_status='pending user decision; no tiers assigned',
                  high_cap_covering_all_traces=64 * math.ceil(max(reason) / 64),
                  content_policy='sql_explanation excluded; supplied reasoning_steps joined with newlines; no rewriting, truncation or semantic review',
                  context_fit_policy='Provisional MySQL/schema/question/Assistant prompt; no thinking-budget instruction yet; targets encoded separately and include EOS',
                  split_status='not assigned; analysis only, not a training run')
    (output / 'sql-statistics.json').write_text(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze_sql(args.source, args.tokenizer, args.output), indent=2))
