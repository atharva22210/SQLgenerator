"""One shared CPU verifier, batch-callable by both future GRPO GPU processes."""
from dataclasses import asdict
from pathlib import Path
import json
import os
import modal
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image

app=modal.App('sqlgen-rl1-mysql-verifier')
volume=modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
image=mysql_image.add_local_python_source('RL','SFT')
DATA=Path('/vol/rl_data/rl-mysql-20261226-v1/final-20261227-v1')
OUTPUT=Path('/vol/rl_verifier/rl1-v1')
CPU_CORES=int(os.environ.get('RL_VERIFIER_CPU_CORES','4'))
MEMORY_MB=int(os.environ.get('RL_VERIFIER_MEMORY_MB','8192'))
if not 4<=CPU_CORES<=8 or MEMORY_MB<8192:
    raise ValueError('Configure4–8 CPU cores and at least8192MB RAM')


@app.cls(image=image,volumes={'/vol':volume},cpu=CPU_CORES,memory=MEMORY_MB,timeout=900,
         max_containers=1,scaledown_window=1200,block_network=True)
@modal.concurrent(max_inputs=2)
class MySQLVerifier:
    # Both GPU processes must use the same parameter values: changing them
    # intentionally creates a distinct Modal class instance/configuration.
    workers:int=modal.parameter(default=4)
    query_ms:int=modal.parameter(default=1000)
    # Preparation recorded references above1000 rows (max15297); use20000
    # here rather than silently truncating or disabling those reference rewards.
    max_rows:int=modal.parameter(default=20000)
    max_bytes:int=modal.parameter(default=4194304)
    connect_seconds:int=modal.parameter(default=3)
    max_queue:int=modal.parameter(default=256)
    max_batch:int=modal.parameter(default=128)

    @modal.enter()
    def setup(self):
        from .service import Verifier,Limits,load_records
        volume.reload()
        self.engine=Verifier(load_records(DATA),OUTPUT/'references',
            Limits(workers=self.workers,query_ms=self.query_ms,max_rows=self.max_rows,max_bytes=self.max_bytes,
                   connect_seconds=self.connect_seconds,max_queue=self.max_queue,max_batch=self.max_batch))
        OUTPUT.mkdir(parents=True,exist_ok=True)
        (OUTPUT/'coverage.json').write_text(json.dumps(self.engine.coverage(),indent=2)+'\n')
        (OUTPUT/'availability.json').write_text(json.dumps({s:self.engine.availability(s) for s in ('train','validation')},indent=2)+'\n')
        volume.commit()

    @modal.method()
    def verify_batch(self,items,split='train'):
        return self.engine.verify_batch(items,split)

    @modal.method()
    def coverage(self):return self.engine.coverage()

    @modal.method()
    def availability(self,split='train'):return self.engine.availability(split)

    @modal.method()
    def benchmark(self):
        from .checks import benchmark
        result=benchmark(self.engine)
        (OUTPUT/'benchmark-128.json').write_text(json.dumps(result,indent=2)+'\n')
        volume.commit();return result

    @modal.exit()
    def shutdown(self):self.engine.close()


@app.function(image=image,cpu=4,memory=8192,timeout=300,volumes={'/vol':volume},block_network=True)
def native_test():
    from .checks import native_tests
    result=native_tests();OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/'native-tests.json').write_text(json.dumps(result,indent=2)+'\n')
    volume.commit();return result


@app.local_entrypoint()
def test():print(json.dumps(native_test.remote(),indent=2))
