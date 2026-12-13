"""Generate fresh direct MySQL answers for the original training questions."""
import hashlib
import json
from pathlib import Path
import re

import modal

app = modal.App("sqlgen-qwen-zero-teacher")
data = modal.Volume.from_name("sqlgen-sft-data", environment_name="main")
cache = modal.Volume.from_name("sqlgen-qwen-teacher-cache", environment_name="main")
bundle = Path("/vol/sft/sft-prep-20261206-v1")
source = bundle / "splits-domain-v2/sql_optional_zero/train.parquet"
out = bundle / "qwen_teacher/qwen-coder7b-zero-train-v1"
revision = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
system = ("Answer the question using the supplied schema. Return exactly one read-only MySQL "
          "SELECT query, optionally starting with WITH. Return SQL only. Do not include reasoning, "
          "explanations, XML tags, SQL comments, or Markdown code fences.")
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "vllm==0.11.0", "transformers==4.56.2", "pyarrow", "sqlglot==29.0.1")
image = image.env({"HF_HUB_OFFLINE":"1", "VLLM_USAGE_STATS":"0","VLLM_USE_V1":"1"})

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_answer(source_id, answer):
    """Accept a completed, single read-only query with no explanation or comments."""
    from sqlglot import ErrorLevel, exp, parse
    from sqlglot.errors import SqlglotError
    body=answer.text.strip()
    # A complete Markdown envelope is presentation only; never salvage a SQL fragment from prose.
    fence=re.fullmatch(r"```(?:sql|mysql)?\s*\n(.*?)\n```",body,re.I|re.S)
    sql=fence[1].strip() if fence else body
    valid=False
    try:
        nodes=parse(sql,read="mysql",error_level=ErrorLevel.RAISE)
        valid=(len(nodes)==1 and isinstance(nodes[0],exp.Query) and not
               any(nodes[0].find(k) for k in (exp.DML,exp.DDL,exp.Into,exp.Lock))
               and not any(n.comments for n in nodes[0].walk())
               and not re.search(r"</?(?:think|sql|budget)\b",sql,re.I))
    except SqlglotError:
        pass
    return dict(source_id=source_id,raw=answer.text,sql=sql,
                accepted=valid and answer.finish_reason=="stop",stop=answer.finish_reason)


@app.function(image=image,gpu="L4",volumes={"/vol":data,"/cache":cache},timeout=21600,max_containers=1)
def generate():
    """Persist each completed batch with source IDs, raw responses and stop reasons."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    import time
    rows = pq.read_table(source,columns=["source_id","schema","question","split"]).to_pylist()
    assert len(rows)==len({r["source_id"] for r in rows})==39759 and all(r["split"]=="train" for r in rows)
    model = Path("/cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots")/revision
    tokenizer = AutoTokenizer.from_pretrained(model,local_files_only=True)
    engine = LLM(model=str(model),dtype="half",max_model_len=4096,max_num_seqs=128,
                 enforce_eager=True,gpu_memory_utilization=.9,seed=42)
    options=SamplingParams(temperature=0,max_tokens=1024)
    raw=out/"raw"
    raw.mkdir(exist_ok=True,parents=True)
    config=dict(source_sha256=digest(source),revision=revision,system=system,temperature=0,
                max_tokens=1024,source_rows=len(rows),gpu="L4",vllm="0.11.0")
    config_path=out/"job.json"
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise ValueError("Existing generation configuration differs")
    config_path.write_text(json.dumps(config))
    start_time=time.monotonic()
    # The first small batch validates the actual teacher output before the full job.
    for start in [0]+list(range(16,len(rows),400)):
        batch=rows[start:start+(16 if start==0 else 400)]
        path=raw/f"part-{start:05}.parquet"
        if path.exists():
            assert pq.read_table(path,columns=["source_id"])["source_id"].to_pylist()==[r["source_id"] for r in batch]
            continue
        prompts=[tokenizer.apply_chat_template(
            [{"role":"system","content":system},{"role":"user","content":f"Schema:\n{r['schema']}\n\nQuestion:\n{r['question']}"}],
            tokenize=False,add_generation_prompt=True) for r in batch]
        results=[]
        for r,response in zip(batch,engine.generate(prompts,options,use_tqdm=False),strict=True):
            answer=response.outputs[0]
            results.append(checked_answer(r["source_id"],answer))
        passed=sum(r["accepted"] for r in results)
        if start==0 and passed<14:
            raise ValueError(f"Smoke failed: only {passed}/16 clean SQL answers")
        tmp=path.with_suffix(".tmp")
        pq.write_table(pa.Table.from_pylist(results),tmp)
        tmp.replace(path)
        data.commit()
        print(f"Attempted {start+len(batch)}/{len(rows)}, batch accepted {passed}/{len(batch)}, elapsed {time.monotonic()-start_time:.0f}s",flush=True)

@app.function(image=image,gpu="L4",volumes={"/vol":data,"/cache":cache},timeout=3600)
def retry_exclusions():
    """Regenerate only malformed direct answers; keep the first passing candidate per ID."""
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    pending=set()
    for path in sorted((out/"raw").glob("part-*.parquet")):
        pending.update(r["source_id"] for r in pq.read_table(path,columns=["source_id","accepted"]).to_pylist()
                       if not r["accepted"])
    rows={r["source_id"]:r for r in pq.read_table(source,columns=["source_id","schema","question"]).to_pylist()
          if r["source_id"] in pending}
    model=Path("/cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots")/revision
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
    engine=LLM(model=str(model),dtype="half",max_model_len=4096,max_num_seqs=128,
               enforce_eager=True,gpu_memory_utilization=.9,seed=42)
    successes=[]
    for attempt in range(4):
        if not pending:
            break
        keys=sorted(pending)
        prompts=[]
        for k in keys:
            row=rows[k]
            messages=[dict(role="system",content=system+" Use valid aliases. Keep the SQL concise; omit all comments."),
                      dict(role="user",content=f"Schema:\n{row['schema']}\n\nQuestion:\n{row['question']}")]
            prompts.append(tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True))
        options=SamplingParams(temperature=.25+.15*attempt,seed=42+attempt,max_tokens=1536)
        for k,result in zip(keys,engine.generate(prompts,options,use_tqdm=False),strict=True):
            answer=checked_answer(k,result.outputs[0])
            if answer["accepted"]:
                successes.append(dict(answer,attempt=attempt+1,temperature=options.temperature))
                pending.remove(k)
        print(f"Retry {attempt+1}: {len(pending)} outstanding",flush=True)
    (out/"retry-answers.json").write_text(json.dumps(successes))
    data.commit()
    return len(successes)
