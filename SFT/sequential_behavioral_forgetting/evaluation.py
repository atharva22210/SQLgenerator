"""Frozen matched prompts, vLLM generation, and isolated MySQL execution."""
import hashlib
import json
from pathlib import Path

import modal
from SFT.sql_finetuning.qwen_sft import train, export
from .protocol import change_budget

app = modal.App('sqlgen-sequential-forgetting-evaluation')
volume = train.volume
image = train.image
BASE = Path('/vol/sft/sequential_behavioral_forgetting')


@app.function(image=image, volumes={'/vol': volume}, timeout=1800, memory=8192)
def prepare_panel(label: str):
    """Freeze 576 SQL questions x three instructions plus 300 abstentions x two.

    Reuse the existing populated MySQL fixtures. Prompt text is recovered from
    the saved masked input, never from fixture INSERTs or reference answers.
    Each abstention uses its original visible instruction (low ceiling 400).
    """
    from training.sft_dataset import iter_examples
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer
    from pretraining_experiments.sft_data_analysis.tokenize import prompt_ids
    volume.reload()
    directory = BASE/label/'evaluation'
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(train.ROOT.parent/'tokenizer')
    manifest = json.loads((train.SQL/'manifest.json').read_text())
    fixtures = json.loads((export.frozen/'fixtures.json').read_text())
    original_prompts = json.loads((export.frozen/'prompts.json').read_text())
    selected = [r for r in fixtures if r['budget'] == 'zero']
    if len(selected) != 576 or len({str(r['source_id']) for r in selected}) != 576:
        raise ValueError('Expected 576 unique frozen SQL questions')
    prompts, panel = [], []
    for row in selected:
        original = original_prompts[row['original_index']]
        text = tokenizer.decode(original, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if not text.startswith('User:\n') or not text.endswith('\n\nAssistant:\n'):
            raise ValueError('Frozen prompt role boundaries differ')
        user = text[len('User:\n'):-len('\n\nAssistant:\n')]
        for budget in ('zero', 'low', 'high'):
            messages = [dict(role='user', content=change_budget(user, budget, manifest['thresholds']))]
            prompts.append(prompt_ids(tokenizer, messages))
            panel.append(dict(row, index=len(panel), id=f"sql:{row['source_id']}:{budget}",
                              kind='sql', budget=budget, caps=manifest['thresholds']))
    for budget in ('zero', 'low'):
        rows = sorted(iter_examples(train.ROOT, f'abstention/val/{budget}'), key=lambda r: r['source_id'])
        if len(rows) != 300:
            raise ValueError('Expected all 300 held-out abstention anchors')
        for row in rows:
            # The assistant-only mask boundary gives an exact training-format prompt.
            prompts.append(row['input_ids'][:row['assistant_spans'][0]['start']])
            panel.append(dict(index=len(panel), id=f"abstention:{row['source_id']}:{budget}",
                              source_id=row['source_id'], group=row['source_group'],
                              kind='abstention', budget=budget, caps=dict(zero=0, low=400)))
    if len(panel) != len({r['id'] for r in panel}) or len(panel) != 2328:
        raise ValueError('Unexpected evaluation panel')
    identity = hashlib.sha256(json.dumps([prompts, panel], sort_keys=True).encode()).hexdigest()
    metadata = dict(panel_sha256=identity, sql_questions=576, sql_prompts=1728,
                    abstention_prompts=600, thresholds=manifest['thresholds'],
                    generation=dict(engine='vllm==0.11.0', temperature=0, max_tokens=1536, seed=42))
    if (directory/'manifest.json').exists() and json.loads((directory/'manifest.json').read_text()) != metadata:
        raise ValueError('Refusing to replace an existing frozen panel')
    for name, value in [('prompts.json', prompts), ('fixtures.json', panel), ('manifest.json', metadata)]:
        (directory/name).write_text(json.dumps(value))
    volume.commit()
    print(json.dumps(metadata), flush=True)
    return str(directory)
