"""Metadata-only merge; no models, SQL server, API secret or GPU are attached."""
from pathlib import Path
import json
import modal
from .launch import cpu_image,volume
app=modal.App('sqlgen-rl-merge-validated')

@app.function(image=cpu_image,volumes={'/vol':volume},cpu=2,memory=8192,timeout=600,scaledown_window=2)
def merge():
    from .merge_validated_rl import merge as operation
    volume.reload()
    root=Path('/vol/rl_data/rl-mysql-20261226-v1')
    result=operation(root,root/'merged-20261227-v1')
    volume.commit();return result

@app.local_entrypoint()
def main():print(json.dumps(merge.remote(),indent=2))
