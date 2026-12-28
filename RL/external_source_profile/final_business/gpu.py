"""Sharded four-budget inference on the existing native-parity-checked SFT export."""

import json
import logging
import os
from pathlib import Path
import time

import modal

from RL.baseline_goldilocks.common import CHECKPOINT, RUN, TOKENIZER, volume, write_json
from RL.external_source_profile.settings import EXPECTED_CHECKPOINT_SHA
from SFT.sequential_behavioral_forgetting.inference import image as inference_image

from .settings import BUDGETS,ROOT

app = modal.App('sqlgen-final-business-gpu')
image = inference_image.add_local_python_source('RL')


@app.function(image=image, volumes={'/vol':volume}, gpu='A10', cpu=4, memory=16384,
              timeout=1100, max_containers=12, scaledown_window=2)
def generate(shard: int, cutoff: float, artifact_root: str = str(ROOT)):
    """Generate one greedy control and eight temperature-1 samples per budget."""
    from tokenizers import Tokenizer
    from vllm import LLM, SamplingParams
    from SFT.sequential_behavioral_forgetting.parity import matched_reference

    logging.getLogger('vllm.inputs.preprocess').setLevel(logging.ERROR)
    volume.reload()
    root = Path(artifact_root).resolve()
    if not root.is_relative_to(Path('/vol/rl_data').resolve()):
        raise ValueError('Unapproved profile artifact root')
    out = root/'generation'/f'{shard:02}'
    done = out/'completion.json'
    if done.exists():
        return json.loads(done.read_text())
    panels = [json.loads(line) for line in (root/'profile-panels'/f'{shard:02}.jsonl').read_text().splitlines()]
    plan = [(budget,row) for row in panels for budget in BUDGETS]
    if not plan:
        return dict(groups=0, planned=0)
    if time.time()>=cutoff-45:
        return dict(groups=0,planned=len(plan))
    export=json.loads((RUN/'preparation.json').read_text())
    if (export['checkpoint']!=str(CHECKPOINT) or export['checkpoint_tokens']!=8_000_025
            or export['checkpoint_sha256']!=EXPECTED_CHECKPOINT_SHA):
        raise ValueError('The inference export is not the original SFT-1 checkpoint')
    cfg=json.loads((RUN/'model/config.json').read_text())
    if cfg['head_dim'] not in (32,64,96,128,160,192,224,256):
        os.environ['VLLM_ATTENTION_BACKEND']='FLEX_ATTENTION'
    engine=LLM(model=str(RUN/'model'),skip_tokenizer_init=True,dtype='bfloat16',
        max_model_len=cfg['max_position_embeddings'],max_num_seqs=64,block_size=16,
        num_gpu_blocks_override=4096,max_num_batched_tokens=4096,gpu_memory_utilization=.5,
        enforce_eager=True,enable_prefix_caching=True,enable_chunked_prefill=True,
        seed=42,generation_config='vllm')
    parity=json.loads((RUN/'parity.json').read_text())
    baseline=json.loads((RUN/'panel.json').read_text())
    check=engine.generate([dict(prompt_token_ids=baseline[i]['prompt_ids']) for i in parity['indices']],
                          SamplingParams(temperature=0,max_tokens=4,ignore_eos=True,detokenize=False),
                          use_tqdm=False)
    matched=matched_reference([list(p.outputs[0].token_ids) for p in check],
                              parity['references']['fp32'],parity['references']['bf16'])
    write_json(out/'parity.json',dict(matched_reference=matched,checkpoint_sha256=EXPECTED_CHECKPOINT_SHA))
    tokenizer=Tokenizer.from_file(str(TOKENIZER/'tokenizer.json'))

    def response(sample):
        ids=list(sample.token_ids)
        body=ids[:-1] if ids and ids[-1]==0 else ids
        text=tokenizer.decode(body,skip_special_tokens=False)
        thinking=text.split('<think>',1)[1].split('</think>',1)[0] if '<think>' in text else ''
        return dict(response=text,response_tokens=len(body),
                    reasoning_tokens=len(tokenizer.encode(thinking.strip(),add_special_tokens=False).ids),
                    thought_present='<think>' in text,thought_closed='</think>' in text,
                    truncated=sample.finish_reason=='length',finish_reason=sample.finish_reason)

    completed=0
    for offset in range(0,len(plan),8):
        if time.time()>=cutoff-25:
            break
        path=out/f'batch-{offset:04}.json'
        if path.exists():
            completed+=len(json.loads(path.read_text()))
            continue
        batch=plan[offset:offset+8]
        prompts=[dict(prompt_token_ids=row['prompt_variants'][budget]['prompt_ids']) for budget,row in batch]
        bounds=[min(1536,cfg['max_position_embeddings']-len(item['prompt_token_ids'])) for item in prompts]
        greedy=engine.generate(prompts,[SamplingParams(temperature=0,max_tokens=n,stop_token_ids=[0],
                                 detokenize=False) for n in bounds],use_tqdm=False)
        samples=engine.generate(prompts,[SamplingParams(n=8,temperature=1,top_p=1,top_k=-1,
            max_tokens=n,seed=42+row['occurrence']*4+BUDGETS.index(budget),stop_token_ids=[0],detokenize=False)
            for (budget,row),n in zip(batch,bounds,strict=True)],use_tqdm=False)
        groups=[dict(example_id=row['example_id'],occurrence=row['occurrence'],source=row['source'],
            split=row['split'],budget=budget,greedy=response(g.outputs[0]),
            samples=[response(s) for s in sample.outputs])
            for (budget,row),g,sample in zip(batch,greedy,samples,strict=True)]
        write_json(path,groups)
        volume.commit()
        completed+=len(groups)
        if completed % 32 == 0 or completed == len(plan):
            print(f'Profile shard {shard}: {completed}/{len(plan)} groups',flush=True)
    summary=dict(shard=shard,groups=completed,planned=len(plan))
    write_json(done,summary)
    volume.commit()
    print(json.dumps(summary),flush=True)
    return summary
