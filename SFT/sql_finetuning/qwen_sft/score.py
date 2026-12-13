"""Run the existing fixture judge on an isolated MySQL 8.4 socket."""
import json
from pathlib import Path
import modal

app=modal.App('sqlgen-qwen-val-local-mysql')
volume=modal.Volume.from_name('sqlgen-sft-data')
image=(modal.Image.from_registry('mysql:8.4',add_python='3.13').entrypoint([])
       .pip_install('pymysql==1.1.2','sqlglot==29.0.1','datasets','tokenizers','DBUtils','python-dotenv')
       .add_local_python_source("SFT.sql_finetuning.qwen_sft", 'pretraining_experiments', 'infra', 'data'))

@app.function(image=image,memory=4096,cpu=2,timeout=10800,volumes={'/vol':volume})
def judge(attempt: str):
    """Use the previous result comparator with a local read-only evaluation user."""
    out = Path('/vol/sft/evaluations') / attempt
    import os,subprocess,time
    from collections import Counter
    from unittest.mock import patch
    from tokenizers import Tokenizer
    import pymysql
    from pretraining_experiments.mysql_sft_pilot.judge import judge_rows
    from SFT.sql_finetuning.qwen_sft.completion import score_completion
    db='/tmp/val-mysql'
    socket='/tmp/val.sock'
    subprocess.run(['mysqld','--initialize-insecure','--user=root','--datadir='+db],check=True)
    server=subprocess.Popen(['mysqld','--user=root','--datadir='+db,'--socket='+socket,
                             '--pid-file=/tmp/val.pid','--skip-networking',
                             '--sql-mode=STRICT_TRANS_TABLES,ONLY_FULL_GROUP_BY,NO_ENGINE_SUBSTITUTION,ANSI_QUOTES'])
    def connect(role):
        conn=pymysql.connect(user='root' if role=='admin' else 'valreader',unix_socket=socket,autocommit=True)
        with conn.cursor() as cursor:
            cursor.execute('SET SESSION max_execution_time=5000')
        return conn
    for _ in range(120):
        try:
            admin=connect('admin')
            break
        except pymysql.Error:
            time.sleep(.5)
    with admin.cursor() as cursor:
        cursor.execute("CREATE USER 'valreader'@'%'")
    admin.close()
    os.environ['MYSQL_EVAL_USER']='valreader'
    tokenizer=Tokenizer.from_file('/vol/sft/sft-prep-20261206-v1/tokenizer/tokenizer.json')
    fixtures=json.loads((out/'fixtures.json').read_text())
    counts={}
    for start in range(0,len(fixtures),256):
        path=out/f'tokens-{start}.json'
        while not path.exists():
            time.sleep(10)
            volume.reload()
        group=fixtures[start:start+256]
        preds=[]
        for row,ids in zip(group,json.loads(path.read_text()),strict=True):
            text=tokenizer.decode([x for x in ids if x!=0],skip_special_tokens=False)
            sql=score_completion(text,row['budget'],'sql','eos',tokenizer)['generated_sql']
            preds.append(dict(index=row['index'],generated_sql=sql,budget=row['budget']))
        with patch('data.ingest_mysql_benchmarks.connect',connect):
            scored=judge_rows(group,preds)
        for r in scored:
            counts.setdefault(r['budget'],Counter()).update(total=1,runnable=r['runnable'],correct=r['correct'],
                                                            order_only=r['same_rows'] and not r['correct'])
        (out/f'scores-{start}.json').write_text(json.dumps(scored))
        volume.commit()
        print(json.dumps(counts),flush=True)
    (out/'execution-results.json').write_text(json.dumps(counts))
    volume.commit()
    server.terminate()
    server.wait(timeout=30)
    return counts
