"""Frozen SQL greedy accuracy and four independently sampled attempts per prompt."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import traceback

import modal
from pretraining_experiments.qwen_sql_teacher.launch import mysql_image

app = modal.App('sqlgen-token-share-pass-at-k')
volume = modal.Volume.from_name('sqlgen-sft-data')
cpu_image = mysql_image.add_local_python_source('SFT.sql_finetuning.token_share', 'SFT.sql_finetuning.qwen_sft.completion', 'pretraining_experiments.sft_data_analysis')


def compare_attempt(executor, context, reference, generated_sql):
    """Contain parser failures caused by generated SQL, preserving real bugs.

    executor takes (fixture SQL, reference SQL, generated SQL). SQLGlot can
    raise an internal AttributeError for malformed sampled expressions instead
    of its normal parse exception. Only errors whose traceback enters SQLGlot
    are classified as invalid attempts; unrelated programming errors propagate.
    Reference/fixture errors returned by the executor remain fatal in score().
    """
    try:
        return executor(context, reference, generated_sql)
    except RecursionError:
        return dict(status='teacher_parser_recursion_error',equal=False)
    except AttributeError as error:
        if not any('sqlglot' in Path(frame.filename).parts for frame in traceback.extract_tb(error.__traceback__)):
            raise
        return dict(status='teacher_parser_internal_error',equal=False,reason=str(error))


def pass_metrics(rows):
    """Aggregate exact fixture verdicts; failures and truncations stay in denominators.

    Four samples give sampled pass@1 = correct samples / 4 and pass@4 = any
    correct sample for each prompt. The latter uses an oracle fixture judge;
    it does not measure the model's ability to choose its best response.
    Greedy accuracy is a separate decoding policy, not sampled pass@1.
    """
    groups = defaultdict(list)
    for row in rows:
        groups[row['budget']].append(row)
        groups['all'].append(row)
        if row['budget'] != 'zero':
            groups['original'].append(row)
    report = {}
    for key, group in groups.items():
        sampled = [r for r in group if r['samples']]
        if any(len(r['samples']) != 4 for r in sampled):
            raise ValueError('pass@4 requires exactly four saved attempts per prompt')
        result = dict(prompts=len(group), greedy_accuracy=sum(r['greedy']['correct'] for r in group)/len(group),
                      greedy_runnable=sum(r['greedy']['status']=='compared' for r in group)/len(group))
        if all('output_tokens' in r['greedy'] for r in group):
            result['greedy_mean_output_tokens'] = sum(r['greedy']['output_tokens'] for r in group)/len(group)
        if sampled:
            result.update(sampled_prompts=len(sampled),
                paired_greedy_accuracy=sum(r['greedy']['correct'] for r in sampled)/len(sampled),
                sampled_pass_at_1=sum(s['correct'] for r in sampled for s in r['samples'])/(4*len(sampled)),
                sampled_pass_at_4=sum(any(s['correct'] for s in r['samples']) for r in sampled)/len(sampled),
                sampled_runnable=sum(s['status']=='compared' for r in sampled for s in r['samples'])/(4*len(sampled)),
                sampled_length_adherence=sum(s['length_adherent'] for r in sampled for s in r['samples'])/(4*len(sampled)))
            if all('output_tokens' in s for r in sampled for s in r['samples']):
                result['sampled_mean_output_tokens_per_attempt'] = sum(s['output_tokens'] for r in sampled for s in r['samples'])/(4*len(sampled))
                result['sampled_mean_output_tokens_for_four'] = sum(s['output_tokens'] for r in sampled for s in r['samples'])/len(sampled)
        report[key] = result
    return report


@app.function(image=cpu_image, cpu=2, memory=4096, timeout=14400, volumes={'/vol':volume})
def score(attempt: str, smoke: bool = False, archived_baseline: bool = False, matched_baseline: bool = False):
    """Judge every saved attempt on isolated fixtures, then aggregate pass metrics."""
    from tokenizers import Tokenizer
    from pretraining_experiments.qwen_sql_teacher.execution import mysql_server, execute_pair
    from SFT.sql_finetuning.qwen_sft.completion import score_completion
    volume.reload()
    root = Path('/vol/sft/evaluations')/attempt
    out = root/('pass4-smoke' if smoke else 'pass4')
    if matched_baseline:
        if archived_baseline or smoke:
            raise ValueError('Select one complete baseline scoring policy')
        root = Path('/vol/sft/evaluations/qwen-c200-zero-8m-val-576-v2')
        out = root/'matched-vllm-token-share-v1'
    if archived_baseline:
        if smoke:
            raise ValueError('Archived baseline scoring uses the complete frozen panel')
        root = Path('/vol/sft/evaluations/qwen-c200-zero-8m-val-576-v2')
        out = root/'strict-rescore-token-share-v1'
        out.mkdir(exist_ok=True)
        fixtures = json.loads((root/'fixtures.json').read_text())
        metadata = dict(archived_baseline=True, indices=list(range(len(fixtures))),
            prompts_sha256=hashlib.sha256((root/'prompts.json').read_bytes()).hexdigest(),
            fixtures_sha256=hashlib.sha256((root/'fixtures.json').read_bytes()).hexdigest(),
            raw_token_sha256={})
        for start in range(0,len(fixtures),256):
            raw_path = root/f'tokens-{start}.json'
            metadata['raw_token_sha256'][raw_path.name] = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            outputs = json.loads(raw_path.read_text())
            if len(outputs) != len(fixtures[start:start+256]):
                raise ValueError('Archived baseline output coverage differs')
            rows = [dict(index=start+i,samples=[],greedy=dict(ids=ids,
                         finish_reason='stop' if 0 in ids else 'length',stop_reason=0 if 0 in ids else None))
                    for i,ids in enumerate(outputs)]
            (out/f'batch-{start:05d}.json').write_text(json.dumps(rows))
        (out/'config.json').write_text(json.dumps(metadata))
    config = json.loads((out/'config.json').read_text())
    for name,key in [('prompts.json','prompts_sha256'),('fixtures.json','fixtures_sha256'),
                     ('model/model.safetensors','model_sha256')]:
        if key in config and hashlib.sha256((root/name).read_bytes()).hexdigest() != config[key]:
            raise ValueError('Frozen evaluation input changed: '+name)
    fixtures = json.loads((root/'fixtures.json').read_text())
    tokenizer = Tokenizer.from_file('/vol/sft/sft-prep-20261206-v1/tokenizer/tokenizer.json')
    rows = []
    with mysql_server() as (admin,reader):
        for path in sorted(out.glob('batch-*.json')):
            score_path = out/('scores-'+path.name)
            if score_path.exists():
                rows.extend(json.loads(score_path.read_text()))
                continue
            chunk = []
            for prediction in json.loads(path.read_text()):
                fixture = fixtures[prediction['index']]
                def judge(value):
                    text = tokenizer.decode([i for i in value['ids'] if i != 0],skip_special_tokens=False)
                    eos = value['finish_reason']=='stop' and value['stop_reason']==0
                    extracted = score_completion(text,fixture['budget'],'sql','eos' if eos else 'token_limit',tokenizer,
                        budget_caps=dict(zero=0,low=55,medium=79,high=512))
                    result = compare_attempt(lambda context,reference,query: execute_pair(admin,reader,context,reference,query),
                                             fixture['context'],fixture['reference'],extracted['generated_sql'])
                    if result['status'] in ('infrastructure_error','fixture_setup_error','reference_execution_error'):
                        raise RuntimeError('Evaluation reference/infrastructure failed: '+str(result))
                    return dict(result,correct=result['status']=='compared' and result['equal'],
                                length_adherent=extracted['length_adherent'],generated_sql=extracted['generated_sql'],
                                finish_reason=value['finish_reason'],output_tokens=len(value['ids']))
                chunk.append(dict(index=prediction['index'],source_id=fixture['source_id'],budget=fixture['budget'],
                                  greedy=judge(prediction['greedy']),samples=[judge(s) for s in prediction['samples']]))
            score_path.write_text(json.dumps(chunk))
            rows.extend(chunk)
            volume.commit()
            print(f'Judged {len(rows)}/{len(config["indices"])} prompts',flush=True)
    if sorted(r['index'] for r in rows) != config['indices']:
        raise ValueError('Evaluation is incomplete or has duplicate prompts')
    report = dict(config=config,metrics=pass_metrics(rows))
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    volume.commit()
    return report
