"""Combine completed SpiderMan checks; never expand sources or generate SQL."""
from pathlib import Path
import json
import modal
from .launch import cpu_image,volume
app=modal.App('sqlgen-rl-spiderman-final-freeze')


@app.function(image=cpu_image,volumes={'/vol':volume},cpu=4,memory=8192,timeout=300,scaledown_window=2)
def freeze():
    from .final_export import read_jsonl,load_student_configuration,finalize,save_json
    volume.reload()
    root=Path('/vol/rl_data/rl-mysql-20261226-v1/finalization-20261226-v1')
    run=root/'spiderman-15min-v1';output=run/'frozen-verified'
    if (output/'completion.json').exists():return json.loads((output/'report.json').read_text())
    candidates=[r for r in read_jsonl(root/'candidates.jsonl') if r['source']=='spiderman']
    semantics=read_jsonl(run/'semantics.jsonl')
    executions=read_jsonl(root/'spiderman-executions.jsonl')
    if len(executions)!=len(candidates):raise ValueError('Native combined results are not complete')
    tokenizer,ceilings=load_student_configuration(Path('/vol/sft/sft-prep-20261206-v1/tokenizer'))
    report=finalize(candidates,semantics,executions,output,tokenizer,ceilings=ceilings,
        official=read_jsonl(root/'official.jsonl'),
        contamination=json.loads((run/'supplemental-contamination.json').read_text()),validation_target=250,
        metadata=dict(scope='SpiderMan-only compressed final preparation',
            semantics=json.loads((run/'semantic-summary.json').read_text()),
            preparation=json.loads((root/'preparation.json').read_text()),
            native_combined_source=str(root/'spiderman-executions.jsonl'),
            budget_policy='Original custom tokenizer; zero prompt; reference SQL is reward metadata only.',
            deadline_note='Semantic calls and native shard results complete; final combine/export required additional time.'))
    save_json(root/'LATEST_FINAL.json',dict(path=str(output),report=str(output/'report.json'),
        training_started=False,prior_incomplete_export_preserved=str(run/'frozen')))
    volume.commit();return report


@app.local_entrypoint()
def main():print(json.dumps(freeze.remote(),indent=2))
