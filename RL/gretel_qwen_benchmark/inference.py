"""Evaluate the pinned Qwen coder on the Gretel GRPO validation prompts."""
import json
import modal

from RL.hyperparameter_search.plan import CAPS, manifests
from RL.infrastructure_selection.part_a_inference.baseline import POOL
from RL.qwen05b_baseline.common import (
    MODEL, OUT, REVISION, SYSTEM, TOKENIZER, cache, digest, volume, write,
)
from RL.qwen05b_baseline.inference import generate_panel
from RL.qwen05b_baseline.protocol import recover_user
from SFT.sequential_behavioral_forgetting.inference import image

app = modal.App('sqlgen-gretel-qwen')
DEST = OUT.with_name('gretel-qwen-20261231-v1')
RUN = OUT.parent/'grpo-gretel-only'/'20261231-gretel-t1-adaptive'


@app.function(image=image.add_local_python_source('RL', 'SFT'), gpu='A10',
              cpu=4, memory=16384, volumes={'/vol': volume, '/cache': cache},
              timeout=1800, scaledown_window=2)
def generate():
    """Recover all 668 user messages and save eight independent draws per pair."""
    from transformers import AutoTokenizer
    from tokenizers import Tokenizer

    volume.reload()
    cache.reload()
    pinned = json.loads((OUT/'manifest.json').read_text())
    saved = json.loads((RUN/'manifest.json').read_text())
    # Filter after assigning validation seeds so source selection cannot renumber them.
    _, validation, first_digest = manifests(
        *(list(map(json.loads, path.read_text().splitlines()))
          for path in (POOL, POOL.with_name('validation.jsonl'))), seed=saved['seed'])
    held = [row for row in validation if row['source'] == 'unused_filtered_gretel']
    if (first_digest != saved['first_pass'] or len(held) != 668
            or CAPS != saved['answer_caps'] or pinned['model'] != MODEL
            or pinned['revision'] != REVISION or pinned['system'] != SYSTEM):
        raise ValueError('Unexpected validation panel, caps or model')

    native = Tokenizer.from_file(str(TOKENIZER/'tokenizer.json'))
    qwen = AutoTokenizer.from_pretrained(pinned['model_path'], local_files_only=True)
    panel = []
    for row in held:
        user = recover_user(native.decode(row['ids'], skip_special_tokens=False))
        ids = qwen.apply_chat_template([dict(role='system', content=SYSTEM),
                                        dict(role='user', content=user)],
                                       tokenize=True, add_generation_prompt=True)
        cap = CAPS[row['budget']]
        if len(ids) + cap > 4096:
            raise ValueError('Would truncate the original prompt or answer budget')
        # score_panel offsets every validation seed, including the small probe.
        panel.append(dict(example=row['example'], budget=row['budget'], user_text=user,
                          group_id=f"{row['example']}:{row['budget']}", prompt_ids=ids,
                          n=8, temperature=1., seed=row['seed']+25000, max_new_tokens=cap))
    manifest = {k: pinned[k] for k in ('model','revision','model_path','system','eos_token_ids')}
    manifest['digest'] = saved['digest']
    path = DEST/'panel.json'
    if path.exists() and json.loads(path.read_text()) != panel:
        raise ValueError('Stale generation cache')
    write(path, panel)
    manifest['panel_sha256'] = digest(path)
    write(DEST/'manifest.json', manifest)
    volume.commit()
    return generate_panel(DEST)
