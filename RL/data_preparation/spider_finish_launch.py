"""One durable CPU worker owns screening, bounded waiting, and final export."""
from pathlib import Path
import json
import modal
from .launch import cpu_image,volume
app=modal.App('sqlgen-rl-spiderman-finish')


@app.function(image=cpu_image,volumes={'/vol':volume},secrets=[modal.Secret.from_name('typesafe-jev')],
              cpu=4,memory=8192,timeout=840,scaledown_window=2)
def finish():
    from .spider_finish import finish as operation
    volume.reload()
    try:return operation(Path('/vol/rl_data/rl-mysql-20261226-v1'),volume.commit)
    finally:volume.commit()


@app.local_entrypoint()
def main():print(json.dumps(finish.remote(),indent=2))
