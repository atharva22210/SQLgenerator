"""Score saved SQL rollouts without changing the training volume or model."""
import json
from pathlib import Path

import modal
from SFT.sequential_behavioral_forgetting.judgment import image, volume

app = modal.App('sqlgen-kl-reward-audit')


@app.function(image=image, volumes={'/vol': volume}, cpu=2, memory=6144, timeout=1800)
def score():
    """Join the pilot and continuation to TRAIN fixtures and return one verdict per draw."""
    import os
    import time
    from unittest.mock import patch
    import pymysql
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from pretraining_experiments.mysql_sft_pilot.judge import judge_rows
    from SFT.sequential_behavioral_forgetting.mysql_runtime import isolated_mysql_server
    from SFT.sql_finetuning.qwen_sft.completion import score_completion

    volume.reload()
    root = Path('/vol/sft/sft-prep-20261206-v1')
    source = root / 'qwen_teacher/qwen-coder7b-full-c200/analysis'
    tokenizer = Tokenizer.from_file(str(root / 'tokenizer/tokenizer.json'))
    runs = Path('/vol/sft/runs')
    rows = []
    for step in range(1, 180):
        phase = 'pilot' if step <= 25 else 'screen250k'
        path = runs / f'grouped-termination-recovery-kl002-20261220-v1-{phase}'
        for r in json.loads((path / f'rollouts-{step:06d}.json').read_text()):
            if r['kind'] == 'sql':
                rows.append(dict(r, step=step, source_id=r['prompt_id'].split(':')[-1]))
    wanted = {r['source_id'] for r in rows}
    fixtures = {}
    for filename in json.loads((source / 'manifest.json').read_text())['files']:
        columns = ['source_id', 'split', 'sql_context', 'sql']
        for batch in pq.ParquetFile(source / filename).iter_batches(columns=columns, batch_size=512):
            for row in batch.to_pylist():
                key = str(row['source_id'])
                if key in wanted:
                    if row['split'] != 'train' or key in fixtures:
                        raise ValueError('Expected unique TRAIN source')
                    fixtures[key] = row
    if fixtures.keys() != wanted or len(rows) != 1364:
        raise ValueError('Incomplete training panel')

    panel, predictions = [], []
    for i, r in enumerate(rows):
        ref = fixtures[r['source_id']]
        panel.append(dict(index=i, group=r['prompt_id'], context=ref['sql_context'], reference=ref['sql']))
        # Only generated_sql is needed. Reasoning length is not part of execution accuracy.
        parsed = score_completion(r['decoded_text'], r['budget'], 'sql',
                                  'eos' if r['completed'] else 'length', tokenizer)
        predictions.append(dict(index=i, generated_sql=parsed['generated_sql']))

    def connect(role):
        conn = pymysql.connect(user='root' if role == 'admin' else 'valreader',
                               unix_socket=socket, autocommit=True)
        with conn.cursor() as cur:
            cur.execute('SET SESSION max_execution_time=5000')
        return conn

    with isolated_mysql_server() as (_, socket):
        for _ in range(120):
            try:
                admin = connect('admin')
                break
            except pymysql.Error:
                time.sleep(.5)
        else:
            raise RuntimeError('MySQL failed to start')
        with admin.cursor() as cur:
            cur.execute("CREATE USER 'valreader'@'%'")
        admin.close()
        os.environ['MYSQL_EVAL_USER'] = 'valreader'
        with patch('data.ingest_mysql_benchmarks.connect', connect):
            outcomes = judge_rows(panel, predictions)
    fields = ('step', 'draw', 'budget', 'advantage', 'teacher_log_probability', 'raw_reward')
    return [dict(out, reference=ref['reference'], **{k: r[k] for k in fields})
            for out, ref, r in zip(outcomes, panel, rows, strict=True)]


@app.local_entrypoint()
def run(output: str):
    """Save scored response records to a new local JSON file outside the repository."""
    results = score.remote()
    print(summarize(results))
    with Path(output).open('x') as stream:
        json.dump(results, stream)


def summarize(rows):
    """Count four-draw groups and within-prompt preferences in score() output.

    A positive advantage rewards a path relative to its peers. Never count it
    as an execution success. Pair counts within a group are correlated.
    """
    from collections import Counter, defaultdict
    from statistics import mean

    groups = defaultdict(list)
    counts = Counter()
    for row in rows:
        groups[row['group']].append(row)
    for group in groups.values():
        if len(group) != 4 or {r['draw'] for r in group} != set(range(4)):
            raise ValueError('Expected four unique draws per prompt')
        good = [r['advantage'] for r in group if r['correct']]
        bad = [r['advantage'] for r in group if not r['correct']]
        counts['correct_positive'] += sum(x > 0 for x in good)
        counts['wrong_positive'] += sum(x > 0 for x in bad)
        if not good:
            counts['all_wrong'] += 1
            counts['all_wrong_positive'] += max(bad) > 0
        elif not bad:
            counts['all_correct'] += 1
        else:
            counts['mixed'] += 1
            counts['correct_mean_higher'] += mean(good) > mean(bad)
            counts['wrong_max_higher'] += max(bad) > max(good)
            counts['mixed_wrong_positive'] += max(bad) > 0
            counts['correct_wins'] += sum(x > y for x in good for y in bad)
            counts['pairs'] += len(good) * len(bad)
    return counts
