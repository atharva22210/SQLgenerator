"""Freeze mechanism probes without selecting examples based on final failures."""
import hashlib
import json
import re
from pathlib import Path
import modal
from SFT.sql_finetuning.qwen_sft import train, export
from .config import BASE, PANEL, STAGE1_EVAL

app = modal.App('sqlgen-forgetting-probe-preparation')


def segment_labels(text, offsets):
    """Assign assistant tokens to format, reasoning or SQL using character offsets.

    Tokens crossing a boundary count as format. No independent substring
    tokenization is used: that could change BPE boundaries and measured NLL.
    """
    spans = []
    for tag,kind in [('think','reasoning'),('sql','sql')]:
        match = re.search('<'+tag+r'>(.*?)</'+tag+'>', text, re.S)
        if match:
            spans.append((match.start(1),match.end(1),kind))
    return [next((kind for start,end,kind in spans if start<=a<b<=end), 'format') for a,b in offsets]


@app.function(image=train.image, volumes={'/vol':train.volume}, memory=8192, timeout=1800)
def prepare_probes(label: str):
    """Freeze 48 SQL question triplets, 16 abstention pairs and TRAIN gradient batches.

    Selection uses a stable hash, stratified by original SQL trace bucket.
    Stage 1 responses are fixed imitation targets, not assumed correct labels.
    Correct/adherent baseline cases are flagged for separate interpretation.
    """
    from training.sft_dataset import iter_examples
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer
    from pretraining_experiments.sft_data_analysis.tokenize import prompt_ids
    train.volume.reload()
    out = BASE/label/'diagnostics'
    out.mkdir(parents=True, exist_ok=True)
    frozen = Path(PANEL)
    prompts = json.loads((frozen/'prompts.json').read_text())
    fixtures = json.loads((frozen/'fixtures.json').read_text())
    scored = json.loads((Path('/vol/sft/evaluations')/STAGE1_EVAL/'scored.json').read_text())
    scores = {r['id']:r for r in scored}
    original = json.loads((export.frozen/'fixtures.json').read_text())
    key = lambda x: hashlib.sha256(('probe-v1:'+str(x)).encode()).hexdigest()
    selected = set()
    for budget in ('low','medium','high'):
        eligible = [r for r in fixtures if r['kind']=='sql' and r['budget']=='zero'
                    and original[r['original_index']]['budget']==budget]
        selected.update(str(r['source_id']) for r in sorted(eligible,key=lambda r:key(r['source_id']))[:16])
    abstention_ids = sorted({r['source_id'] for r in fixtures if r['kind']=='abstention'}, key=key)[:16]
    tokenizer = load_tokenizer(train.ROOT.parent/'tokenizer')
    cases = []
    forced_prompts, forced_fixtures = [], []
    for row,prompt in zip(fixtures,prompts,strict=True):
        if (row['kind']=='sql' and str(row['source_id']) not in selected) or (
            row['kind']=='abstention' and row['source_id'] not in abstention_ids):
            continue
        baseline = scores[row['id']]
        text = baseline['text']
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        cases.append(dict(id=row['id'], source_id=str(row['source_id']), kind=row['kind'],
            budget=row['budget'], prompt=prompt, target=encoded['input_ids']+[tokenizer.eos_token_id],
            segments=segment_labels(text,encoded['offset_mapping'])+['format'],
            baseline_correct=baseline['correct'], baseline_adherent=baseline['length_adherent']))
        if row['kind']=='sql' and row['budget']=='zero':
            prefix = '<budget>zero</budget>\n<sql>\n'
            forced_prompts.append(prompt+tokenizer.encode(prefix,add_special_tokens=False))
            forced_fixtures.append(dict(row, index=len(forced_fixtures), response_prefix=prefix))
    # Training-only rows make gradient diagnostics observational measurements,
    # never optimizer updates on validation data. Keep the batches fixed.
    gradients = {}
    for budget in ('zero','low','high'):
        rows = sorted(iter_examples(train.SQL, 'sql/train/'+budget), key=lambda r:key(r['example_id']))
        gradients['sql/'+budget] = rows[:2]
    rows = sorted(iter_examples(train.ROOT,'abstention/train/low'),key=lambda r:key(r['example_id']))
    gradients['abstention/low'] = rows[:2]
    value = dict(cases=cases, gradients=gradients, selected_sql_questions=sorted(selected),
                 selection='stable_hash_v1_16_per_original_bucket',
                 interpretation='Fixed Stage 1 targets; report all and baseline-correct/adherent subsets.')
    path = out/'probes.json'
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError('Refusing to change an existing diagnostic panel')
    path.write_text(json.dumps(value))
    (out/'readable_prompts.json').write_text(json.dumps({case['id']:tokenizer.decode(
        case['prompt'],skip_special_tokens=False,clean_up_tokenization_spaces=False) for case in cases}))
    forced = out/'forced_sql_prefix'
    forced.mkdir(exist_ok=True)
    (forced/'prompts.json').write_text(json.dumps(forced_prompts))
    (forced/'fixtures.json').write_text(json.dumps(forced_fixtures))
    train.volume.commit()
    print(f'Frozen {len(cases)} diagnostic prompts, {len(forced_prompts)} SQL-prefix interventions',flush=True)
    return str(path)
