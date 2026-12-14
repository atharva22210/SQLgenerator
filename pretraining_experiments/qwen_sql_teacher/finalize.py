"""CPU-only preview and finalization of an already completed teacher run."""
from collections import Counter
import json
from pathlib import Path
import modal

from .launch import cpu_image,volume

app = modal.App('sqlgen-qwen-finalize-bins')


@app.function(image=cpu_image,cpu=4,memory=16384,timeout=21600,retries=0,
              scaledown_window=2,volumes={'/vol':volume})
def finish(bundle_name,output_name,thresholds,preview=False):
    """Inspect candidate counts or finalize+verify every retained response.

    No GPU function is called. The frozen generation job stays untouched even
    if export code has changed; checksums bind its completed analysis to export.
    """
    import pyarrow.parquet as pq
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer
    from .pipeline import load_job,verify,finalize,atomic_json
    from .export import verify_export
    if any(Path(n).name != n or n in ('','.','..') for n in (bundle_name,output_name)):
        raise ValueError('Bundle and output must be directory names')
    volume.reload()
    bundle = Path('/vol/sft')/bundle_name
    output = bundle/'qwen_teacher'/output_name
    job,_ = load_job(output)
    stats = json.loads((output/'analysis/manifest.json').read_text())
    if stats['job_fingerprint'] != job['fingerprint']:
        raise ValueError('Analysis belongs to a different frozen job')
    if preview:
        counts = {str(tuple(cuts)):Counter() for cuts in thresholds}
        for name,meta in stats['files'].items():
            path = output/'analysis'/name;verify(path,meta)
            for row in pq.read_table(path,columns=['split','reasoning_tokens']).to_pylist():
                for cuts in thresholds:
                    low,medium,high = cuts;n=row['reasoning_tokens']
                    budget = 'excluded' if not 1 <= n <= high else 'low' if n <= low else 'medium' if n <= medium else 'high'
                    counts[str(tuple(cuts))][row['split']+'/'+budget] += 1
        return dict(source_rows=stats['retained'],candidates={k:dict(v) for k,v in counts.items()})
    tokenizer = load_tokenizer(bundle/'tokenizer')
    manifest = finalize(output,tokenizer,*thresholds,checkpoint=volume.commit)
    try:
        verification = verify_export(output,tokenizer)
    except Exception:
        manifest['ready'] = False
        atomic_json(output/'tokenized/manifest.json',manifest);volume.commit()
        raise
    volume.commit()
    return dict(path=str(output/'tokenized'),manifest=manifest,verification=verification)


@app.local_entrypoint()
def main(bundle: str='sft-prep-20261206-v1',output_name: str='qwen-coder7b-full-c200',
         low_max: int=55,medium_max: int=79,high_max: int=512,preview: bool=False):
    """Preview rounded quantile candidates, or export explicitly chosen cuts."""
    thresholds = [[55,79,512],[55,80,512],[50,80,512]] if preview else [low_max,medium_max,high_max]
    call = finish.spawn(bundle,output_name,thresholds,preview)
    print(json.dumps(dict(call_id=call.object_id,preview=preview,thresholds=thresholds),indent=2))
