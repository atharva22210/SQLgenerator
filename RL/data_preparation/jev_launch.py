"""CPU-only JEV audit in rl-exp. No GPU, filtering or training is launched."""
from pathlib import Path
import json
import modal

app=modal.App('sqlgen-rl-jev-sample-audit')
volume=modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
image=modal.Image.debian_slim(python_version='3.13').add_local_python_source('RL')


@app.function(image=image,volumes={'/vol':volume},secrets=[modal.Secret.from_name('typesafe-jev')],
              cpu=2,memory=2048,timeout=3600,scaledown_window=2)
def audit():
    """Resume request-hash caches on the frozen four-source panel."""
    from RL.data_preparation.jev_audit import run
    volume.reload()
    try:
        return run(Path('/vol/rl_data/rl-mysql-20261226-v1'),volume.commit)
    finally:
        # Preserve successful request caches even when another request fails.
        volume.commit()


@app.local_entrypoint()
def main():
    result=audit.remote()
    print(json.dumps(result,indent=2))
