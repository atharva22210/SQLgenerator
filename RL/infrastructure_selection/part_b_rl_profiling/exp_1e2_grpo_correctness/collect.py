"""Freeze one version-zero SFT-1 batch for trainer correctness and later replay."""
import json


import modal
from RL.baseline_goldilocks.common import volume, write_json, TOKENIZER
from .sampler import app as sampler_app, sample, OUT
from RL.verifier.launch import image as verifier_image

app = modal.App('sqlgen-1e2-rollouts')
app.include(sampler_app)


@app.function(image=verifier_image, volumes={'/vol': volume}, cpu=4, memory=8192,
              timeout=300, retries=0, scaledown_window=2, block_network=True)
def verify():
    """Replay exactly the sampled IDs against training fixtures in private MySQL."""
    from tempfile import TemporaryDirectory
    from transformers import PreTrainedTokenizerFast
    from SFT.sql_finetuning.qwen_sft.completion import score_completion
    from RL.external_source_profile.final_business.export import frozen_rows
    from RL.external_source_profile.final_business.profile import guarded_batch
    from RL.external_source_profile.scoring import parseable
    from RL.verifier.service import Verifier, Limits
    volume.reload()
    batch = json.loads((OUT/'sample.json').read_text())
    tokenizer = PreTrainedTokenizerFast.from_pretrained(TOKENIZER, local_files_only=True)
    items, answers = [], []
    for p in batch['groups']:
        for a in p['answers']:
            ids = a['ids']
            text = tokenizer.decode(ids[:-1] if ids[-1] == 0 else ids, skip_special_tokens=False)
            behavior = score_completion(text, p['budget'], 'sql', 'eos' if ids[-1]==0 else 'limit',
                                        tokenizer, budget_caps=dict(zero=0, low=55, medium=79, high=512))
            a['adherent'] = behavior['length_adherent']
            a['format_adherent'] = behavior['format_adherent']
            items.append(dict(example_id=p['example'], rollout_id=str(len(items)), response=text))
            answers.append(a)
    rows = [r for r in frozen_rows({i['example_id'] for i in items}) if r['verifier_split']=='train']
    with TemporaryDirectory() as cache:
        engine = Verifier(rows, cache, Limits(workers=4, max_rows=20000))
        try:
            for i in range(0, len(items), 128):
                chunk = items[i:i+128]
                results = guarded_batch(engine, chunk, 'train')
                for item, r in zip(chunk, results, strict=True):
                    if any(item[k] != r[k] for k in ('example_id','rollout_id')):
                        raise ValueError('Misaligned reward')
                    # Match the business-pool correction, preserving raw failure evidence.
                    reward = r['reward']
                    if reward is None and r.get('extracted_sql') and r['failure_reason']=='mysql_unavailable_1525':
                        reward = 0
                    if reward not in (0, 1):
                        raise ValueError(f"Unscored response: {r['failure_reason']}")
                    answers[int(item['rollout_id'])].update(
                        reward=reward, raw_status=r['execution_status'], reason=r['failure_reason'],
                        formatted=r['format_compliant'], parseable=parseable(item['response']))
        finally:
            engine.close()
    write_json(OUT/'batch.json', batch)
    volume.commit()
    return len(answers), sum(a['reward'] for a in answers)


@app.local_entrypoint()
def main():
    """Reuse committed stages after interruption. No optimizer runs here."""
    if not exists.remote('sample.json'):
        sample.remote()
    if not exists.remote('batch.json'):
        print(verify.remote())


@app.function(image=verifier_image, volumes={'/vol': volume}, timeout=30, scaledown_window=2)
def exists(name: str):
    """Check only the named stage on a refreshed volume snapshot."""
    volume.reload()
    return (OUT/name).exists()
