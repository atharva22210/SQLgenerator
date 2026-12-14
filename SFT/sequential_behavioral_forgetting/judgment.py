"""CPU MySQL scoring and paired forgetting; no GPU dependencies at import."""
import hashlib
import json
from pathlib import Path
import modal
from .protocol import explicit_abstention, summarize, forgetting
app = modal.App('sqlgen-sequential-forgetting-mysql')
volume = modal.Volume.from_name('sqlgen-sft-data')
wandb_secret = modal.Secret.from_name('wandb-secret', required_keys=['WANDB_API_KEY'])
# Install before attaching live source mounts: Modal forbids build steps after
# add_local_python_source. Keep the judge's MySQL/dependency recipe unchanged.
image = (modal.Image.from_registry('mysql:8.4', add_python='3.13').entrypoint([])
    .pip_install('pymysql==1.1.2', 'sqlglot==29.0.1', 'datasets', 'tokenizers',
                 'DBUtils', 'python-dotenv', 'wandb==0.31.0')
    .add_local_python_source('SFT.sequential_behavioral_forgetting',
        'SFT.sql_finetuning.qwen_sft', 'pretraining_experiments', 'infra', 'data'))


@app.function(image=image, volumes={'/vol': volume}, secrets=[wandb_secret],
              cpu=2, memory=4096, timeout=14400)
def judge(evaluation_name: str, baseline_name: str = '', stage_tokens: int = 0,
          entity: str = 'dkbsingh7-iit-delhi', wandb_mode: str = 'offline'):
    """Score all saved outputs and paired losses using the shared MySQL judge.

    SQL accuracy compares result rows on the frozen populated fixture. The
    abstention detector is explicitly a lexical proxy, not an LLM judge.
    """
    import os
    import subprocess
    import time
    from unittest.mock import patch
    import pymysql
    from tokenizers import Tokenizer
    from pretraining_experiments.mysql_sft_pilot.judge import judge_rows
    from SFT.sql_finetuning.qwen_sft.completion import score_completion
    import wandb
    if wandb_mode not in ('online', 'offline', 'disabled'):
        raise ValueError('Unknown tracking mode')
    volume.reload()
    out = Path('/vol/sft/evaluations')/evaluation_name
    if (out/'results.json').exists():
        return json.loads((out/'results.json').read_text())
    panel = json.loads((out/'fixtures.json').read_text())
    raw = Tokenizer.from_file('/vol/sft/sft-prep-20261206-v1/tokenizer/tokenizer.json')
    class Encoder:
        def encode(self, text, add_special_tokens=False):
            return raw.encode(text, add_special_tokens=add_special_tokens).ids
    scored = []
    for start in range(0, len(panel), 256):
        generations = json.loads((out/f'generations-{start}.json').read_text())
        for row, generated in zip(panel[start:start+256], generations, strict=True):
            ids = generated['ids']
            text = row.get('response_prefix','')+raw.decode([x for x in ids if x != 0], skip_special_tokens=False)
            # EOS is the only configured stop; finish_reason is authoritative
            # even when an engine version omits the terminal stop ID from ids.
            stopped = generated['finish_reason'] == 'stop'
            metrics = score_completion(text, row['budget'], row['kind'],
                                       'eos' if stopped else 'length', Encoder(), budget_caps=row['caps'])
            scored.append(dict(row, **metrics, text=text, truncated=not stopped,
                               abstention_detected=stopped and explicit_abstention(text),
                               unexpected_thinking=row['budget']=='zero' and '<think' in text.lower()))
    db, socket = '/tmp/forgetting-mysql', '/tmp/forgetting.sock'
    subprocess.run(['mysqld', '--initialize-insecure', '--user=root', '--datadir='+db], check=True)
    server = subprocess.Popen(['mysqld', '--user=root', '--datadir='+db, '--socket='+socket,
        '--pid-file=/tmp/forgetting.pid', '--skip-networking',
        '--sql-mode=STRICT_TRANS_TABLES,ONLY_FULL_GROUP_BY,NO_ENGINE_SUBSTITUTION,ANSI_QUOTES'])
    def connect(role):
        conn = pymysql.connect(user='root' if role=='admin' else 'valreader', unix_socket=socket, autocommit=True)
        with conn.cursor() as cur:
            cur.execute('SET SESSION max_execution_time=5000')
        return conn
    try:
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
        sql_rows = [r for r in scored if r['kind']=='sql']
        # Score chunks durably: generation or judgment can resume independently.
        for start in range(0, len(sql_rows), 96):
            path = out/f'execution-{start}.json'
            group = sql_rows[start:start+96]
            if not path.exists():
                with patch('data.ingest_mysql_benchmarks.connect', connect):
                    judged = judge_rows(group, [dict(index=r['index'], generated_sql=r['generated_sql']) for r in group])
                path.write_text(json.dumps(judged))
                volume.commit()
            for row, execution in zip(group, json.loads(path.read_text()), strict=True):
                row.update({k:execution[k] for k in ('correct','runnable','error')})
        for row in scored:
            if row['kind']=='abstention':
                row['correct'] = row['abstention_detected'] and row['format_adherent']
            row['joint_success'] = row['correct'] and row['length_adherent']
            row['strict_success'] = row['joint_success'] and row['format_adherent']
        results = dict(summary=summarize(scored), stage_tokens=stage_tokens,
                       abstention_metric='Explicit missing-context response proxy; raw answers saved for review.')
        if baseline_name:
            before = json.loads((out.parent/baseline_name/'scored.json').read_text())
            results['forgetting'] = forgetting(before, scored)
        (out/'scored.json').write_text(json.dumps(scored))
        # One evaluation history per stage gives Stage 2 a real 2M/4M/8M
        # forgetting curve, rather than three unrelated one-point runs.
        tracking_name = evaluation_name.rsplit('-tokens-', 1)[0]+'-evaluation'
        with wandb.init(entity=entity, project='sqlgen-sequential-behavioral-forgetting',
                         name=tracking_name, job_type='evaluation',
                         id=hashlib.sha256(tracking_name.encode()).hexdigest()[:24],
                         mode=wandb_mode, dir=str(out),
                         resume='allow' if wandb_mode=='online' else None) as run:
            run.define_metric('stage_tokens')
            run.define_metric('*', step_metric='stage_tokens')
            metrics = dict(stage_tokens=stage_tokens)
            for name, values in results['summary'].items():
                metrics.update({f'eval/{name}/{k}':v for k,v in values.items() if isinstance(v,(int,float))})
            for name, values in results.get('forgetting', {}).items():
                metrics.update({f'forgetting/{name}/{k}_pp':v for k,v in values['drop_pp'].items()})
                metrics.update({f'forgetting/{name}/{k}':v for k,v in values.items() if isinstance(v,(int,float))})
            run.log(metrics)
            results['tracking_mode'] = wandb_mode
            results['wandb_url'] = run.url if wandb_mode=='online' else None
        (out/'results.json').write_text(json.dumps(results, indent=2))
        volume.commit()
        print(json.dumps(results), flush=True)
        return results
    finally:
        server.terminate()
        server.wait(timeout=30)
