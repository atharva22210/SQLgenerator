"""Read existing mounted metadata on CPU; never alter corpora or allocate GPUs."""
import json
from pathlib import Path
import modal
from data.prepare_pretrain_data import image as base

app = modal.App('sqlgen-gretel-curriculum-audit')
volume = modal.Volume.from_name('sqlgen-sft-data', environment_name='main')
historical = modal.Volume.from_name('sqlgen-data', environment_name='main')
posttrain = modal.Volume.from_name('post-train-data', environment_name='main')
image = base.add_local_python_source('RL', 'data', 'infra')


@app.function(image=image, volumes={'/vol':volume, '/historical':historical,
                                  '/posttrain':posttrain}, cpu=2, memory=8192,
              timeout=600, scaledown_window=2)
def inventory():
    """Return file paths, byte counts, Parquet shapes and small manifest contents.

    Metadata exposes which source and training identities are actually mounted.
    Large tensor/token payloads are deliberately neither read nor downloaded.
    """
    import pyarrow.parquet as pq
    result = {'files':[], 'errors':[]}
    for root in map(Path, ['/vol/sft', '/vol/rl_data', '/historical', '/posttrain']):
        for path in sorted(root.rglob('*')):
            if not path.is_file():
                continue
            item = dict(path=str(path), bytes=path.stat().st_size)
            if path.suffix == '.parquet':
                try:
                    p = pq.ParquetFile(path)
                    item.update(rows=p.metadata.num_rows, columns=p.schema_arrow.names)
                except Exception as error:
                    result['errors'].append(dict(path=str(path),error=str(error)))
            if path.suffix == '.json' and path.stat().st_size < 100000 and any(
                word in path.name for word in ('manifest','identity','exposure','execution','provenance','history','summary','job')):
                try:
                    item['metadata'] = json.loads(path.read_text())
                except (ValueError, OSError):
                    pass
            result['files'].append(item)
    return result


@app.function(image=image, volumes={'/vol':volume, '/historical':historical,
                                  '/posttrain':posttrain}, cpu=2, memory=8192,
              timeout=600, scaledown_window=2)
def audit(files):
    """Run only source filtering against measured historical metadata on CPU."""
    from RL.gretel_curriculum_audit.audit import audit_existing
    return audit_existing(files)


@app.function(image=image, volumes={'/vol':volume}, cpu=2, memory=8192,
              timeout=360, scaledown_window=2)
def schemas(previous):
    """Compare exact schemas only after the bounded source filter finishes."""
    from RL.gretel_curriculum_audit.audit import audit_schema_overlap
    return audit_schema_overlap(previous)


@app.local_entrypoint()
def main(audit_sources: bool = False, schema_overlap: bool = False, schema_index: bool = False):
    root=Path('RL/gretel_curriculum_audit')
    if schema_index:
        result=schemas.remote(dict(accepted_source_ids=[]))
        destination=root/'schema-index.json'
    elif schema_overlap:
        previous=json.loads((root/'audit.json').read_text())
        if (root/'schema-index.json').exists():
            index=json.loads((root/'schema-index.json').read_text())
            previous.update({k:index[k] for k in ('historical_schema_keys','historical_ddl_keys','original_sft_schema_rows')})
        result=schemas.remote(previous)
        result.pop('historical_schema_keys',None);result.pop('historical_ddl_keys',None)
        destination=root/'schema-overlap.json'
    elif audit_sources:
        inventory_result=json.loads((root/'inventory.json').read_text())
        result=audit.remote(inventory_result['files'])
        destination=root/'audit.json'
    else:
        result = inventory.remote()
        destination = root/'inventory.json'
    destination.write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(output=str(destination),files=len(result.get('files',[])),
                         funnel=result.get('funnel'),errors=result['errors'])))
