"""One disposable optimizer step on existing verified pairs to check wiring."""

from hashlib import sha256
import json

import modal

from RL.baseline_goldilocks.common import TOKENIZER,volume,write_json
from RL.verifier.launch import image
from .pool import archive,balanced
from .settings import OUTPUT
from .train import app as training_app,train_block

app=modal.App('sqlgen-gawpo-optimizer-smoke')
app.include(training_app)


@app.function(image=image,volumes={'/vol':volume},cpu=4,memory=8192,
              timeout=160,block_network=True)
def prepare():
    from tokenizers import Tokenizer
    volume.reload()
    tokenizer=Tokenizer.from_file(str(TOKENIZER/'tokenizer.json'))
    pairs,anchors=archive(tokenizer)
    active,_,_=balanced([],{r['example_id']:[r] for r in pairs},8)
    chosen=anchors[:8]
    payload=dict(pairs=active,replay=chosen,batches=[
        dict(pairs=[r['example_id'] for r in active],replay=[r['example_id'] for r in chosen])])
    path=OUTPUT/'blocks'/'smoke'/'selection.json'
    write_json(path,payload)
    identity=sha256(path.read_bytes()).hexdigest()
    volume.commit()
    return identity


@app.local_entrypoint()
def main():
    result=train_block.remote('smoke',0,None,prepare.remote())
    print('GAW_OPTIMIZER_SMOKE',json.dumps(result),flush=True)
