"""Detached CPU coordinator; only inference allocates a GPU."""
import json
import modal
from .common import OUT,volume,write
from .prepare import app as prep_app,prepare,image
from .inference import app as gpu_app,generate
from .score import app as score_app,score

app=modal.App('sqlgen-qwen05b-rl-baseline')
for child in (prep_app,gpu_app,score_app):app.include(child)


@app.function(image=image,volumes={'/vol':volume},cpu=1,memory=2048,timeout=2400,scaledown_window=2)
def run():
    """Resume immutable cached stages, then persist the final native SQL scores."""
    prepare.remote();volume.reload();write(OUT/'state.json',dict(stage='generation'));volume.commit()
    generate.remote();volume.reload();write(OUT/'state.json',dict(stage='scoring'));volume.commit()
    result=score.remote();volume.reload();write(OUT/'state.json',result);volume.commit();return result


@app.local_entrypoint()
def main():
    call=run.spawn()
    print(json.dumps(dict(function_call_id=call.object_id,artifact_root=str(OUT)),indent=2))
