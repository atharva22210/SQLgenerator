"""Explicit, audited continuation when only the rollout cap changes."""
from pathlib import Path
import copy
import json
import shutil
import torch


def migrate_output_cap(source,destination,identity,digest):
    """Fork saved weights/optimizer/sampler/RNG without resetting token progress.

    Only max_new_tokens may change. The source stays immutable and a provenance
    record names its checksum, update and tokens. Old journals remain available
    in the source directory; history and fixed probes are carried into the fork.
    Calling again after the destination advances must never overwrite its state.
    """
    source,destination=Path(source),Path(destination)
    if source.resolve()==destination.resolve():raise ValueError('Cap changes require a separate run label')
    saved=torch.load(source/'latest.pt',map_location='cpu',weights_only=True)
    old=saved['identity'];expected=copy.deepcopy(old)
    before=old['settings']['max_new_tokens'];after=identity['settings']['max_new_tokens']
    expected['settings']['max_new_tokens']=after
    if before==after or expected!=identity:raise ValueError('Only the output cap may change during this migration')
    evidence=dict(source=str(source),source_checkpoint_sha256=digest(source/'latest.pt'),
        source_update=saved['update'],source_tokens=saved['tokens'],
        changes=dict(max_new_tokens=dict(before=before,after=after)),
        inherited='model, optimizer, sampler, Python/Torch/CUDA RNG; original 2M schedule')
    destination.mkdir(parents=True,exist_ok=True);record=destination/'resume-provenance.json'
    if (destination/'latest.pt').exists():
        if not record.exists() or json.loads(record.read_text())!=evidence:
            raise ValueError('Destination exists without matching cap-change provenance')
        return evidence
    saved['identity']=identity;saved['run_id']=destination.name
    temporary=destination/'latest.writing.pt';torch.save(saved,temporary)
    for name in ('history.jsonl','probe-rows.json','generation-initial.json'):
        if (source/name).exists():shutil.copyfile(source/name,destination/name)
    record.write_text(json.dumps(evidence,indent=2));temporary.replace(destination/'latest.pt')
    return evidence
