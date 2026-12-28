"""Single durable CPU job for existing-data recovery, using immutable source copy."""
from pathlib import Path
import json,modal
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image
app=modal.App('sqlgen-rl-existing-hard-recovery-v2')
volume=modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
image=mysql_image.add_local_dir('/private/tmp/rl-hard-recovery-v2-snapshot/RL','/root/RL')
@app.function(image=image,volumes={'/vol':volume},secrets=[modal.Secret.from_name('typesafe-jev')],cpu=4,memory=8192,timeout=1400,include_source=True)
def recover():
    from RL.data_preparation.hard_recovery_v2 import run
    volume.reload()
    try:return run(volume.commit)
    finally:volume.commit()
@app.local_entrypoint()
def main():print(json.dumps(recover.remote(),indent=2),flush=True)
