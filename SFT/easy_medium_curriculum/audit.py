"""Read-only post-run checkpoint, repetition and export-provenance inspection."""
from collections import Counter
import json
from pathlib import Path
import modal
from .common import RUN,SOURCE,CHECKPOINT,CHECKPOINT_SHA,volume,write,digest
from .prepare import image

app=modal.App('sqlgen-sft3-artifact-audit')


def checkpoint_directories(root):
    """Select numeric segment folders; `epoch-plans.json` is metadata, not a checkpoint."""
    return sorted((p for p in root.glob('epoch-*') if p.is_dir() and p.name.removeprefix('epoch-').isdigit()),
                  key=lambda p:int(p.name.removeprefix('epoch-')))


@app.function(image=image,volumes={'/vol':volume},cpu=2,memory=8192,timeout=300,scaledown_window=2)
def audit(readme_text:str='', test_source:str='', git_commit:str=''):
    """Verify saved bytes/tensors/Adam steps; report actual source exposure.

    This inspects metadata and counters, not model predictions or reference
    answers. Existing semantic/execution eligibility is never repeated here.
    """
    import torch
    from SFT.target_domain_adaptation.worker import state_hash
    from RL.baseline_goldilocks.metrics import describe
    volume.reload();manifest=json.loads((RUN/'manifest.json').read_text())
    implementation=json.loads((RUN/'implementation.json').read_text())
    for name,sha in implementation['code_sha256'].items():
        if digest(Path(__file__).with_name(name))!=sha:
            raise ValueError('Training implementation changed before artifact audit: '+name)
    snapshots={}
    for package in ('easy_medium_curriculum','target_domain_adaptation'):
        for source in Path(__file__).parent.parent.joinpath(package).glob('*.py'):
            destination=RUN/'implementation_snapshot'/'SFT'/package/source.name
            destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(source.read_bytes())
            snapshots[str(destination.relative_to(RUN))]=digest(destination)
    if readme_text:(RUN/'README.md').write_text(readme_text)
    if test_source:
        tests=RUN/'implementation_snapshot/tests';tests.mkdir(parents=True,exist_ok=True)
        (tests/'test_sft3_planning.py').write_text(test_source)
    write(RUN/'source-snapshot.json',dict(git_baseline_commit=git_commit,artifacts=snapshots,
        original_training_implementation_hashes_verified=True,
        scope='SFT-3 plus SFT-2 helper sources; tracked infrastructure uses the recorded Git baseline; shared RL verifier/metrics and project environment are also required from this workspace'))
    if digest(CHECKPOINT)!=CHECKPOINT_SHA:raise ValueError('Original SFT-1 changed')
    if digest(SOURCE/'manifest.json')!=manifest['source_manifest_sha256']:
        raise ValueError('SFT-2 manifest changed')
    source_manifest=json.loads((SOURCE/'manifest.json').read_text())
    for name,sha in source_manifest['artifacts'].items():
        if digest(SOURCE/name)!=sha:raise ValueError('Original SFT-2 input changed: '+name)
    if digest(RUN/'validation.json')!=digest(SOURCE/'validation.json'):
        raise ValueError('Filtered validation is not byte-identical to the original eligible validation')
    old_best=json.loads((SOURCE/'best.json').read_text())
    if digest(SOURCE/'best.pt')!=old_best['sha256']:raise ValueError('Selected SFT-2 checkpoint changed')
    write(RUN/'source-input-integrity.json',dict(original_checkpoint_sha256=CHECKPOINT_SHA,
        original_sft2_artifacts_verified=len(source_manifest['artifacts']),validation_byte_identity_verified=True,
        original_sft2_best_sha256_verified=True))
    for name,sha in manifest['artifacts'].items():
        if digest(RUN/name)!=sha:raise ValueError('Frozen SFT-3 input changed: '+name)
    pools={s:json.loads((RUN/(s+'-tokenized.json')).read_text()) for s in ('easy','medium','replay')}
    if any(r['budget']!='zero' for s in ('easy','medium') for r in pools[s]):
        raise ValueError('New-domain adaptation acquired a nonzero thinking target')
    plans=json.loads((RUN/'epoch-plans.json').read_text());record_presentations=Counter()
    results={};exposures={};previous_tokens=previous_update=0
    for folder in checkpoint_directories(RUN):
        if not (folder/'result.json').exists():continue
        result=json.loads((folder/'result.json').read_text())
        stage=int(folder.name.removeprefix('epoch-'))
        for update in plans[str(stage)]:record_presentations.update((source,index) for source,index in update)
        checkpoint=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True,mmap=True)
        if digest(folder/'checkpoint.pt')!=result['checkpoint_sha256'] or state_hash(checkpoint['model'])!=result['parameter_sha256']:
            raise ValueError('Saved tensor/file integrity failed: '+folder.name)
        if checkpoint['manifest_sha256']!=digest(RUN/'manifest.json') or checkpoint['initializer_sha256']!=CHECKPOINT_SHA:
            raise ValueError('Saved checkpoint provenance mismatch')
        steps={int(v['step']) for v in checkpoint['optimizer']['state'].values() if 'step' in v}
        if steps!={checkpoint['update']}:raise ValueError('Adam step counter mismatch')
        if not previous_tokens<checkpoint['input_tokens']<=6_000_000 or checkpoint['update']<=previous_update:
            raise ValueError('Input/update counters did not advance')
        results[folder.name]=dict(file_sha256_verified=True,saved_tensor_hash_verified=True,
            synchronized_rank_hashes=len(set(result['rank_parameter_sha256']))==1,
            optimizer_step=checkpoint['update'],input_tokens=checkpoint['input_tokens'],
            supervised_tokens=checkpoint['supervised_tokens'],optimizer_fresh=result['optimizer_fresh'],
            optimizer_resumed=result['optimizer_resume'])
        presentations=checkpoint['presentations'];exposure={};expected_presentations=Counter()
        for (source,index),count in record_presentations.items():
            expected_presentations[source+':'+pools[source][index]['example_id']]+=count
        if dict(expected_presentations)!=presentations:raise ValueError('Checkpoint presentation counters differ from frozen draw plan')
        for source,pool in pools.items():
            # Use serialized-row indices: repeated question IDs across thinking
            # budgets must not accidentally multiply each other's exposure.
            counts=[record_presentations.get((source,i),0) for i in range(len(pool))]
            exposure[source]=dict(pool_size=len(pool),unique_seen=sum(c>0 for c in counts),
                repetition=describe(counts),presentations=checkpoint['source_examples'].get(source,0),
                input_tokens=checkpoint['source_input_tokens'].get(source,0),
                supervised_tokens=sum(c*r['supervised_tokens'] for c,r in zip(counts,pool,strict=True)))
        if sum(exposure[s]['supervised_tokens'] for s in pools)!=checkpoint['supervised_tokens']:
            raise ValueError('Presentation-derived supervision counters differ from training')
        exposure['input_token_shares']={s:exposure[s]['input_tokens']/checkpoint['input_tokens'] for s in pools}
        exposure['supervised_token_shares']={s:exposure[s]['supervised_tokens']/checkpoint['supervised_tokens'] for s in pools}
        exposure['replay_budget_presentations']=checkpoint['replay_budget_presentations']
        exposures[folder.name]=exposure
        previous_tokens=checkpoint['input_tokens'];previous_update=checkpoint['update']
    if (RUN/'best.json').exists():
        best=json.loads((RUN/'best.json').read_text())
        if digest(RUN/'best.pt')!=best['sha256'] or digest(best['source_checkpoint'])!=best['sha256']:
            raise ValueError('Best copy integrity failed')
        results['best']=dict(epoch=best['epoch'],exact_selected_copy_verified=True)
    write(RUN/'checkpoint-integrity.json',results);write(RUN/'repetition-statistics.json',exposures)
    from .saved_analysis import analyze_saved
    analysis=analyze_saved() if (RUN/'best.json').exists() else None
    volume.commit();return dict(checkpoints=results,exposure=exposures,
        paired_transitions=analysis['transitions'] if analysis else None,artifact_root=str(RUN))


@app.local_entrypoint()
def main():
    import subprocess
    folder=Path(__file__).parent
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    test=folder.parent.parent/'tests/test_sft3_planning.py'
    result=audit.remote((folder/'README.md').read_text(),test.read_text(),commit)
    print(json.dumps(result,indent=2))
