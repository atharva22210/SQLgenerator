"""Parallel native SQL-first generation; immutable source snapshot per launch."""
import json
from pathlib import Path
import modal
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image

app=modal.App('sqlgen-hard-generation-v2')
volume=modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
image=mysql_image.add_local_python_source('RL','pretraining_experiments')


@app.function(image=image,volumes={'/vol':volume},secrets=[modal.Secret.from_name('typesafe-jev')],
              cpu=2,memory=4096,timeout=1300,max_containers=4,scaledown_window=2)
def generate(shard,shards,cutoff):
    from RL.data_preparation.hard_generation_v2 import run
    volume.reload()
    return run(shard,shards,volume.commit,cutoff)


@app.function(image=image,volumes={'/vol':volume},cpu=.5,memory=1024,timeout=1300)
def coordinator(cutoff):
    calls=[generate.spawn(i,4,cutoff) for i in range(4)]
    root=Path('/vol/rl_data/rl-mysql-20261226-v1/hard-extension-20261227-v2/generation')
    import time
    while time.time()<cutoff+10:
        volume.reload();rows=[];summaries=[]
        for i in range(4):
            path=root/f'shard-{i:02d}/records.jsonl'
            if path.exists():rows.extend(json.loads(s) for s in path.read_text().splitlines() if s)
            s=root/f'shard-{i:02d}/summary.json'
            if s.exists():summaries.append(json.loads(s.read_text()))
        root.mkdir(parents=True,exist_ok=True)
        tmp=root/'records.tmp';tmp.write_text(''.join(json.dumps(r,default=str)+'\n' for r in rows));tmp.replace(root/'records.jsonl')
        (root/'summary.json').write_text(json.dumps(dict(records=len(rows),shards=summaries,cutoff=cutoff,no_policy_training=True),indent=2))
        volume.commit()
        if all(c.get(timeout=0) is not None for c in []) and len(summaries)==4 and time.time()>cutoff-20:break
        time.sleep(8)
    return dict(records=len(rows),path=str(root/'records.jsonl'))


@app.local_entrypoint()
def main():
    from datetime import datetime,timezone
    cutoff=datetime(2026,12,26,19,0,0,tzinfo=timezone.utc).timestamp()
    print(json.dumps(coordinator.remote(cutoff)))
