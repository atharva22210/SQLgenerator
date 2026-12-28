"""Publish only the bounded recovery receipt; no paid worker/model is launched."""
from pathlib import Path
import json
import modal
from .recovery_existing import freeze_completed


def main():
    local=Path('/private/tmp/rl-hard-extension-existing-recovery')
    summary=freeze_completed(local)
    volume=modal.Volume.from_name('sqlgen-sft-data',environment_name='main')
    root='/rl_data/rl-mysql-20261226-v1/hard-extension-20261226-v1/recovery/'
    with volume.batch_upload(force=False) as upload:
        for name in ['records.jsonl','summary.json']:
            upload.put_file(local/name,root+name)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
