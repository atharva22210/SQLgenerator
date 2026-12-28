"""Two-GPU host; torchrun owns workers and only the parent commits files."""
import json
import os
import subprocess
import sys
import time
import modal
from training.config import image as base_image
from .common import RUN, volume, write

app=modal.App('sqlgen-sft3-training')
image=base_image.add_local_python_source('SFT','RL')


@app.function(image=image,gpu='A10:2',cpu=8,memory=32768,timeout=1800,scaledown_window=2,volumes={'/vol':volume})
def train(epoch:int,deadline:float,smoke:bool=False):
    """Persist both smoke gates or one resumable token segment without any W&B secret."""
    volume.reload();started=time.time()
    def execute(module,args,world=2):
        command=[sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={world}','-m',module,*args]
        subprocess.run(command,check=True,timeout=max(1,deadline-time.time()-15),env=dict(os.environ,OMP_NUM_THREADS='2',WANDB_MODE='disabled'))
    try:
        if smoke:
            if not (RUN/'smoke-1gpu/result.json').exists():
                execute('SFT.easy_medium_curriculum.worker',['--epoch','1','--deadline',str(deadline),'--smoke'],world=1)
                volume.commit()
            execute('distributed_training.cuda_preflight',[])
            if not (RUN/'smoke-2gpu/result.json').exists():
                execute('SFT.easy_medium_curriculum.worker',['--epoch','1','--deadline',str(deadline),'--smoke'])
            result={f'{w}gpu':json.loads((RUN/f'smoke-{w}gpu/result.json').read_text()) for w in (1,2)}
        else:
            path=RUN/f'epoch-{epoch}'/'result.json'
            if path.exists():return json.loads(path.read_text())
            execute('SFT.easy_medium_curriculum.worker',['--epoch',str(epoch),'--deadline',str(deadline)])
            result=json.loads(path.read_text())
        write(RUN/('smoke-gpu-allocation.json' if smoke else f'epoch-{epoch}/gpu-allocation.json'),
              dict(gpus=2,seconds=time.time()-started,gpu_seconds=2*(time.time()-started)))
        volume.commit();return result
    finally:
        # Worker failures leave logs and any complete snapshots recoverable.
        volume.commit()
