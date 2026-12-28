"""Bounded final-preparation jobs, independent from historical experiment runs."""
import json
from pathlib import Path
import modal
from .launch import cpu_image,volume

app=modal.App('sqlgen-rl-final-preparation')
ROOT=Path('/vol/rl_data/rl-mysql-20261226-v1')
FINAL=ROOT/'finalization-20261226-v1'


@app.function(image=cpu_image,volumes={'/vol':volume},cpu=4,memory=8192,timeout=1200,scaledown_window=2)
def prepare():
    from .final_prepare import prepare as operation
    volume.reload();return operation(ROOT,FINAL,volume.commit)


@app.local_entrypoint()
def main():print(json.dumps(prepare.remote(),indent=2))
