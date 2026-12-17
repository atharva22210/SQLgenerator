"""Evaluate the selected screening checkpoint on paired held-out SQL prompts."""
from collections import Counter
import json
import random
from pathlib import Path

import modal

from training.config import ROOT, image
from SFT.sql_finetuning.initial_sft.training_smoke import volume

app = modal.App('sqlgen-sft-checkpoint-evaluation')
bundle = Path('/vol/sft/sft-prep-20261206-v1')
checkpoint = Path('/vol/sft/runs/decay-screen-20261210-muon-32768-wd0/latest.pt')
def directory(large, seen_train=False):
    name = 'grouped-dev600-v1' if large else 'low-dev8'
    if seen_train:
        name = 'seen-train50-seed42'
    return Path('/vol/sft/evaluations') / f'muon-32k-wd0-{name}'


def development_panel(rows, donors, exposed):
    """Partition connected schema families, then sample across domain and complexity."""
    parent = {}

    def root(group):
        parent.setdefault(group, group)
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    for donor in donors:
        a, b = root(donor['source_schema_group']), root(donor['provided_schema_group'])
        parent[max(a, b)] = min(a, b)
    dev = {root(row['schema_group']) for row in exposed}
    sizes = Counter(root(row['schema_group']) for row in rows)
    groups = sorted(set(sizes) - dev)
    rng = random.Random(42)
    rng.shuffle(groups)
    count = sum(sizes[g] for g in dev)
    for group in groups:
        if abs(count + sizes[group] - len(rows)/2) < abs(count - len(rows)/2):
            dev.add(group)
            count += sizes[group]
    assignment = {str(row['source_id']): ('dev' if root(row['schema_group']) in dev else 'final')
                  for row in rows}
    old = {row['source_id'] for row in exposed}
    pool = [r for r in rows if r['source_id'] not in old and root(r['schema_group']) in dev]
    rng.shuffle(pool)
    pool.sort(key=lambda r: (r['domain'], r['sql_complexity']))
    if len(pool) < 600:
        raise ValueError('Insufficient development questions')
    # One random offset along the sorted strata gives proportional coverage.
    offset = rng.random()
    return [pool[int((i + offset) * len(pool) / 600)] for i in range(600)], assignment


db_image = image.add_local_dir(ROOT / 'infra', '/root/infra')


@app.function(image=image, gpu='A10', volumes={'/vol': volume}, timeout=86400)
def generate(large: bool = False, seen_train: bool = False):
    """Freeze a question panel and generate independently at each requested budget.

    The development panels use four budgets. The training diagnostic samples
    50 IDs from the checkpoint's consumed question order and pairs zero/high.
    Gold SQL and INSERT values stay exclusively on the judging side.
    """
    import pyarrow.parquet as pq
    import torch
    from pretraining_experiments.sft_data_analysis.messages import BUDGET_CAPS

    selected = pq.read_table(bundle / 'splits-domain-v2/sql/val/low.parquet').slice(0, 8).to_pylist()
    output = directory(large, seen_train)
    output.mkdir(parents=True, exist_ok=True)
    state = torch.load(checkpoint.with_name('step-248-screen.pt'), weights_only=True, map_location='cpu', mmap=True)
    if seen_train:
        if large:
            raise ValueError('Choose either development or seen-training questions')
        # A question advances the sampler cursor only after it enters a real batch.
        seen = state['questions'][:state['cursor']]
        ids = random.Random(42).sample(seen, 50)
        train = pq.read_table(bundle / 'splits-domain-v2/sql_optional_zero/train.parquet').to_pylist()
        selected = [row for row in train if str(row['source_id']) in ids]
        if len(selected) != 50:
            raise ValueError('Expected 50 matched seen question IDs')
    if large:
        rows = pq.read_table(bundle / 'splits-domain-v2/sql_optional_zero/val.parquet').to_pylist()
        donors = pq.read_table(bundle / 'abstention-v1/val.parquet',
                               columns=['source_schema_group', 'provided_schema_group']).to_pylist()
        selected, assignment = development_panel(rows, donors, selected)
        (output / 'assignments.json').write_text(json.dumps(assignment))
        print('Frozen split:', dict(Counter(assignment.values())), flush=True)
    ids = {row['source_id'] for row in selected}
    sources = pq.read_table(bundle / 'prepared/mysql-candidates.parquet',
                            columns=['id', 'sql_context'], filters=[('id', 'in', list(ids))])
    contexts = {row['id']: row['sql_context'] for row in sources.to_pylist()}
    panel = []
    for row in selected:
        for budget in (('zero', 'high') if seen_train else BUDGET_CAPS):
            panel.append(dict(index=len(panel), kind='sql', budget=budget, source_id=row['source_id'],
                              schema=row['schema'], question=row['question'], group=row['schema_group'],
                              reference=row['sql'], context=contexts[row['source_id']]))
    output.mkdir(parents=True, exist_ok=True)
    panel_file = output / 'panel.json'
    if panel_file.exists() and json.loads(panel_file.read_text()) != panel:
        raise ValueError('Existing panel differs')
    panel_file.write_text(json.dumps(panel))
    assert state['update'] == 248 and state['tokens'] == 8192034 and state['weight_decay'] == 0
    generate_panel(state, panel, output)


def generate_panel(state, panel, output):
    """Greedily decode frozen fixtures and persist each completed response."""
    import torch
    from model.transformer_35m import Transformer, TransformerConfig
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer
    from SFT.sql_finetuning.initial_sft.generate import generate_completion

    model = Transformer(TransformerConfig(**state['model_config']))
    model.load_state_dict(state['model'])
    model.cuda().eval()
    tokenizer = load_tokenizer(bundle / 'tokenizer')
    for row in panel:
        path = output / f"prediction-{row['index']}.json"
        if path.exists():
            continue
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = generate_completion(model, tokenizer, row, 'cuda', 1536)
        path.write_text(json.dumps(prediction))
        volume.commit()
        print(f"Saved generation {row['index'] + 1}/{len(panel)}", flush=True)


@app.function(image=db_image, volumes={'/vol': volume}, region='ap-southeast', timeout=14400,
              secrets=[modal.Secret.from_name('mysql-secret'), modal.Secret.from_name('mysql-eval-secret')])
def score(large: bool = False, partial: bool = False, seen_train: bool = False, midpoint: bool = False):
    """Return counts at each budget and persist per-generation MySQL verdicts."""
    from SFT.sql_finetuning.initial_sft.evaluate import score_predictions
    from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer

    output = directory(large, seen_train)
    if midpoint:
        output = midpoint_directory
    panel = json.loads((output / 'panel.json').read_text())
    if partial:
        from collections import defaultdict
        groups = defaultdict(list)
        for fixture in panel:
            groups[fixture['source_id']].append(fixture)
        present = {path.name for path in output.glob('prediction-*.json')}
        panel = [r for group in groups.values()
                 if len(group) == 4 and all(f"prediction-{r['index']}.json" in present for r in group)
                 for r in group]
        if not panel:
            raise ValueError('No complete budget groups')
        print(f'Scoring {len(panel)} paired responses from {len(present)} saved files', flush=True)
    predictions = [json.loads((output / f"prediction-{r['index']}.json").read_text()) for r in panel]
    tokenizer = load_tokenizer(bundle / 'tokenizer')
    rows = []
    for start in range(0, len(panel), 64):
        rows.extend(score_predictions(panel[start:start+64], predictions[start:start+64], tokenizer, mysql=True))
        print(f'Scored {len(rows)}/{len(panel)}', flush=True)
    counts = {}
    for row in rows:
        group = counts.setdefault(row['budget'], Counter())
        group.update(total=1, correct=row['correct'], adherent=row['length_adherent'],
                     runnable=row['runnable'], joint=row['joint_sql_success'],
                     truncated=row['stop_reason'] == 'token_limit')
    file = 'scores-partial.json' if partial else 'scores.json'
    (output / file).write_text(json.dumps(rows))
    print(json.dumps(counts), flush=True)
    volume.commit()
    return counts


@app.local_entrypoint()
def main(large: bool = False):
    generate.remote(large)
    print(json.dumps(score.remote(large), indent=2))


midpoint_directory = Path('/vol/sft/evaluations/muon-32k-wd0-step496-paired-v1')


@app.function(image=image, gpu='A10', max_containers=1, volumes={'/vol': volume}, timeout=7200)
def generate_midpoint():
    """Reuse exact prompt fixtures from the screen, with saved baseline verdicts.

    Sample whole development questions before looking at correctness. Reindex
    the two panels together, keeping the old index for reproducible pairing.
    """
    import torch

    state = torch.load(checkpoint, weights_only=True, map_location='cpu', mmap=True)
    if (state['update'], state['tokens'], state['run_id']) != (496, 16384438, 'ejcll7a9'):
        raise ValueError('Expected the selected 16.384M-token checkpoint')
    panel = []
    for split, folder, scores_file in [
        ('train', directory(False, True), 'scores.json'),
        ('development', directory(True), 'scores-partial.json'),
    ]:
        fixtures = json.loads((folder / 'panel.json').read_text())
        scores = {r['index']: r for r in json.loads((folder / scores_file).read_text())}
        eligible = [r for r in fixtures if r['budget'] in ('zero', 'high') and r['index'] in scores]
        ids = sorted({r['source_id'] for r in eligible})
        chosen = set(random.Random(42).sample(ids, 50))
        start = len(panel)
        for row in eligible:
            if row['source_id'] in chosen:
                old = scores[row['index']]
                panel.append(dict(row, index=len(panel), split=split, original_index=row['index'],
                                  baseline_correct=old['correct'], baseline_adherent=old['length_adherent']))
        if len(panel) - start != 100:
            raise ValueError('Expected 50 complete zero/high pairs')
    midpoint_directory.mkdir(parents=True, exist_ok=True)
    path = midpoint_directory / 'panel.json'
    if path.exists() and json.loads(path.read_text()) != panel:
        raise ValueError('Panel changed')
    path.write_text(json.dumps(panel))
    generate_panel(state, panel, midpoint_directory)
