"""Frozen Gretel verifier; same sandbox as SpiderMan, separate dataset registry."""
import json
from pathlib import Path
import modal
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image

app=modal.App('sqlgen-gretel-rl-verifier')
volume=modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
image=mysql_image.add_local_python_source('RL','SFT')
ROOT=Path('/vol/rl_data/gretel-rl-20261228-v1/frozen')


@app.cls(image=image,cpu=4,memory=8192,volumes={'/vol':volume},timeout=600,
         max_containers=1,scaledown_window=300,block_network=True)
@modal.concurrent(max_inputs=2)
class GretelVerifier:
    @modal.enter()
    def setup(self):
        from RL.verifier.service import Verifier,Limits,load_records
        volume.reload();self.manifest=json.loads((ROOT/'manifest.json').read_text())
        self.engine=Verifier(load_records(ROOT),ROOT/'reference-cache',Limits(workers=8,max_rows=20000))

    @modal.method()
    def verify_batch(self,items,split='train'):return self.engine.verify_batch(items,split)

    @modal.method()
    def coverage(self):return dict(self.engine.coverage(),grpo_ready=self.manifest['grpo_ready'])

    @modal.method()
    def availability(self,split='train'):return self.engine.availability(split)

    @modal.exit()
    def close(self):self.engine.close()
