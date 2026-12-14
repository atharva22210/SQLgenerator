"""One-GPU offline vLLM generation; CPU MySQL checks and tokenization afterward."""
import json
from pathlib import Path
import time

import modal

from data.prepare_pretrain_data import ROOT, image as cpu_base
from .core import Config

app = modal.App('sqlgen-qwen-sql-teacher')
volume = modal.Volume.from_name('sqlgen-sft-data', environment_name='main')
cache = modal.Volume.from_name('sqlgen-qwen-teacher-cache', create_if_missing=True, environment_name='main')


def with_code(image):
    """Copy named source directories; never upload local credentials/artifacts."""
    for name in ('data','infra','pretraining_experiments','training'):
        image = image.add_local_dir(ROOT/name, '/root/'+name)
    return image


cpu_image = with_code(cpu_base)
# vLLM owns its CUDA/Torch environment. Do not install it into the student's
# Python 3.13 / Torch 2.10 project environment or alter that project's lockfile.
gpu_image = with_code(
    modal.Image.from_registry('nvidia/cuda:12.8.1-devel-ubuntu22.04', add_python='3.12')
    .entrypoint([])
    .pip_install('vllm==0.11.0','transformers==4.57.6','sqlglot==30.31.0',
                 'pyarrow==26.0.1','modal==1.6.3')
    .env({'HF_HOME':'/cache/huggingface','VLLM_CACHE_ROOT':'/cache/vllm','TOKENIZERS_PARALLELISM':'false'})
    .add_local_file(ROOT/'pyproject.toml','/root/pyproject.toml')
    .add_local_file(ROOT/'uv.lock','/root/uv.lock'))
# Exact MySQL major/minor matches the fresh audit engine; no hosted DB secret.
mysql_image = with_code(
    modal.Image.from_registry('mysql:8.4.13', add_python='3.13').entrypoint([])
    .uv_sync(str(ROOT), extra_options='--locked --no-group model',uv_version='0.13.7',frozen=False,
             env={'UV_DEFAULT_INDEX':'https://pypi.org/simple','UV_INDEX_URL':'https://pypi.org/simple'}))


@app.function(image=gpu_image,gpu='L4',cpu=4,memory=16384,timeout=86400,
              max_containers=1,scaledown_window=2,retries=0,
              volumes={'/vol':volume,'/cache':cache})
def generate_gpu(output_path):
    """Load one BF16 7B teacher, resume committed batches, and release the GPU."""
    from vllm import LLM, SamplingParams
    from .core import teacher_messages
    from .pipeline import generate, load_job, atomic_json, journal_batches
    volume.reload(); cache.reload()
    output = Path(output_path)
    job,_ = load_job(output)
    # Avoid another model load if a previous detached invocation finished.
    if (output/'generation.json').exists():
        existing = json.loads((output/'generation.json').read_text())
        if existing['job_fingerprint'] != job['fingerprint']:
            raise ValueError('Completed generation refers to different inputs')
        list(journal_batches(output))
        return existing
    config = Config(**job['config']).validate()
    started = time.monotonic()
    llm = LLM(model=config.model,revision=config.revision,tokenizer_revision=config.revision,
              dtype='bfloat16',tensor_parallel_size=1,max_model_len=config.max_model_len,
              max_num_seqs=config.max_num_seqs,max_num_batched_tokens=4096,
              gpu_memory_utilization=config.gpu_memory_utilization,
              enable_prefix_caching=True,enable_chunked_prefill=True,enforce_eager=True,
              generation_config='vllm',seed=config.seed,trust_remote_code=False,disable_log_stats=False)
    teacher_tokenizer = llm.get_tokenizer()
    cache.commit()

    def teacher(rows):
        prompts,params,indices = [],[],[]
        values = [None]*len(rows)
        for index,row in enumerate(rows):
            ids = teacher_tokenizer.apply_chat_template(teacher_messages(row),tokenize=True,add_generation_prompt=True)
            available = config.max_model_len-len(ids)
            if available < 64:
                values[index] = dict(text='',finish_reason='error',error='teacher_prompt_over_context',
                                     prompt_tokens=len(ids),output_tokens=0)
                continue
            prompts.append(dict(prompt_token_ids=ids));indices.append(index)
            params.append(SamplingParams(temperature=0.0,top_p=1.0,seed=config.seed,
                                        max_tokens=min(config.max_new_tokens,available)))
        if prompts:
            outputs = llm.generate(prompts,params,use_tqdm=False)
            for index,result in zip(indices,outputs):
                completion = result.outputs[0]
                values[index] = dict(text=completion.text,finish_reason=completion.finish_reason,
                                     prompt_tokens=len(result.prompt_token_ids),output_tokens=len(completion.token_ids))
        return values

    report = generate(output,teacher,volume.commit)
    report['gpu_phase_seconds_including_model_load'] = time.monotonic()-started
    report['gpu'] = 'L4:1'
    atomic_json(output/'generation.json',report);volume.commit()
    return report


@app.function(image=mysql_image,cpu=4,memory=8192,timeout=86400,retries=0,
              scaledown_window=2,volumes={'/vol':volume})
def compare_mysql(output_path):
    """Run the conditional result-equality policy on CPU after GPU shutdown."""
    from .execution import mysql_server,execute_pair
    from .pipeline import compare,atomic_json
    volume.reload()
    with mysql_server() as (admin,reader):
        with admin.cursor() as cur:
            cur.execute('SELECT VERSION(),@@sql_mode,UTC_TIMESTAMP()')
            version,mode,clock = cur.fetchone()
        report = compare(output_path,lambda context,old,new:execute_pair(admin,reader,context,old,new),volume.commit)
        report.update(mysql_version=version,sql_mode=mode,evaluation_clock_utc=str(clock))
        atomic_json(Path(output_path)/'execution.json',report);volume.commit()
    return report


@app.function(image=cpu_image,cpu=4,memory=16384,timeout=86400,retries=0,
              scaledown_window=2,volumes={'/vol':volume})
def run(bundle_name,output_name,settings,final_thresholds=None,reuse_from=''):
    """Orchestrate sequential stages; a new dataset is never auto-promoted."""
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer
    from .pipeline import prepare_job,measure,finalize,import_generations
    volume.reload()
    if Path(bundle_name).name != bundle_name:
        raise ValueError('Bundle must be one directory name')
    bundle = Path('/vol/sft')/bundle_name
    output = prepare_job(bundle,output_name,Config(**settings));volume.commit()
    if reuse_from:
        if Path(reuse_from).name != reuse_from or reuse_from in ('.','..'):
            raise ValueError('Reuse source must be one job directory name')
        reused = import_generations(output,bundle/'qwen_teacher'/reuse_from,volume.commit)
        print(json.dumps({'reused_committed_answers':reused['reused_rows']}),flush=True)
    if final_thresholds is not None:
        # Explicit export path has no GPU call; it uses measured teacher data.
        return finalize(output,load_tokenizer(bundle/'tokenizer'),*final_thresholds,checkpoint=volume.commit)
    generated = generate_gpu.remote(str(output))
    compare_mysql.remote(str(output))
    volume.reload()
    measured = measure(output,load_tokenizer(bundle/'tokenizer'),checkpoint=volume.commit)
    return dict(path=str(output),generation=generated,analysis=measured)


@app.local_entrypoint()
def main(bundle: str='sft-prep-20261206-v1',output_name: str='qwen-coder7b-sql',
         limit_tasks: int=0,batch_size: int=64,finalize: bool=False,
         low_max: int=0,medium_max: int=0,high_max: int=0,max_num_seqs: int=16,reuse_from: str=''):
    """Submit detached generation/analysis, or export with user-chosen thresholds.

    Full run defaults to the three existing positive-reasoning cohorts. Zero,
    chat and abstention are outside this pass. Use --limit-tasks 100 for a small
    explicitly requested pilot; actual throughput determines the full cost.
    """
    config = Config(limit_tasks=limit_tasks,batch_size=batch_size,max_num_seqs=max_num_seqs).validate()
    thresholds = None
    if finalize:
        if not 0 < low_max < medium_max < high_max <= 4096:
            raise ValueError('Provide --low-max, --medium-max and --high-max explicitly')
        thresholds = [low_max,medium_max,high_max]
    elif any((low_max,medium_max,high_max)):
        raise ValueError('Thresholds are used only with --finalize')
    call = run.spawn(bundle,output_name,config.to_dict(),thresholds,reuse_from)
    print(json.dumps(dict(call_id=call.object_id,path=f'/vol/sft/{bundle}/qwen_teacher/{output_name}',
                         final_training_dataset_ready=False,finalize_requested=finalize),indent=2))
