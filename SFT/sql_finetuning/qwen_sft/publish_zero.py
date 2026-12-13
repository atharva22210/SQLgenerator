"""Publish a versioned training release after all zero-style responses exist."""
import json
import shutil
from collections import Counter
from pathlib import Path

import modal
from SFT.sql_finetuning.qwen_sft.qwen_zero import out, source, bundle, data, digest

app = modal.App("sqlgen-publish-qwen-zero")
image = (modal.Image.debian_slim(python_version="3.13")
         .uv_pip_install("transformers==4.56.2","pyarrow","sqlglot==29.0.1")
         .add_local_file("pyproject.toml","/root/pyproject.toml")
         .add_local_file("uv.lock","/root/uv.lock")
         .add_local_python_source("SFT.sql_finetuning.qwen_sft", "data", "pretraining_experiments"))


@app.function(image=image,volumes={"/vol":data},timeout=10800,memory=6144)
def publish(wait: bool = False, recovered: bool = False):
    """Verify source alignment and loss masks; publish the combined manifest last."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pretraining_experiments.sft_data_analysis.analyze import CONTEXT, load_tokenizer
    from pretraining_experiments.sft_data_analysis.messages import sql_messages
    from pretraining_experiments.sft_data_analysis.tokenize import (
        SCHEMA,encode_conversations,validate_encoded,source_identity)
    if wait:
        import time
        last=out/"raw"/"part-39616.parquet"
        for _ in range(300):
            if last.exists():
                break
            time.sleep(30)
            data.reload()
        else:
            raise TimeoutError("Generation has not published the final shard")
    old=out.parent/"qwen-coder7b-full-c200/tokenized"
    release=out.parent/"qwen-coder7b-full-c200-plus-zero-v1/tokenized"
    if recovered:
        release=out.parent/"qwen-coder7b-full-c200-plus-zero-v2/tokenized"
    retries={r["source_id"]:r for r in json.loads((out/"retry-answers.json").read_text())} if recovered else {}
    manifest=json.loads((old/"manifest.json").read_text())
    assert manifest["ready"] and "sql/train/zero" not in manifest["buckets"]
    rows=pq.read_table(source).to_pylist()
    job=json.loads((out/"job.json").read_text())
    assert job["source_sha256"]==digest(source) and job["source_rows"]==len(rows)==39759
    tokenizer=load_tokenizer(bundle/"tokenizer")
    zero="sql/train/zero"
    dest=release/zero
    dest.mkdir(parents=True,exist_ok=True)
    subset=dict(rows=0,files=[])
    exclusions=[]
    covered=set()
    for start in [0]+list(range(16,len(rows),400)):
        batch=rows[start:start+(16 if start==0 else 400)]
        path=out/"raw"/f"part-{start:05}.parquet"
        raw=pq.read_table(path).to_pylist()
        pending=[]
        conversations=[]
        for src,answer in zip(batch,raw,strict=True):
            key=src["source_id"]
            assert key==answer["source_id"] and key not in covered and src["split"]=="train"
            covered.add(key)
            if key in retries:
                assert not answer["accepted"] and retries[key]["accepted"]
                answer=retries[key]
            if not answer["accepted"]:
                exclusions.append(dict(source_id=key,reason="teacher_format_or_parse"))
                continue
            record=dict(src,budget="zero",reasoning="",sql=answer["sql"])
            messages=sql_messages(record)
            if any(tok in m["content"] for m in messages for tok in (tokenizer.pad_token,tokenizer.eos_token)):
                exclusions.append(dict(source_id=key,reason="reserved_token"))
                continue
            meta=source_identity(src,"sql","train","zero")
            meta["example_id"]="qwen:train:zero:"+str(key)
            pending.append(meta)
            conversations.append(messages)
        encoded=[]
        for meta,example in zip(pending,encode_conversations(tokenizer,conversations),strict=True):
            if example["sequence_length"]>CONTEXT:
                exclusions.append(dict(source_id=meta["source_id"],reason="over_context"))
                continue
            record=dict(**meta,**example)
            validate_encoded(record,tokenizer.eos_token_id)
            encoded.append(record)
        rel=f"{zero}/part-{start:05}.parquet"
        target=release/rel
        pq.write_table(pa.Table.from_pylist(encoded,schema=SCHEMA),target,compression="zstd")
        assert pq.read_table(target).to_pylist()==encoded
        manifest["files"][rel]=dict(bytes=target.stat().st_size,sha256=digest(target),rows=len(encoded))
        subset["rows"]+=len(encoded)
        subset["files"].append(rel)
    assert len(covered)==len(rows)==subset["rows"]+len(exclusions)
    manifest["buckets"][zero]=subset
    # Copy only manifest-bound legacy shards; checksum both the copy and all new buckets.
    for rel,meta in manifest["files"].items():
        target=release/rel
        if not rel.startswith(zero+"/"):
            target.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(old/rel,target)
        if digest(target)!=meta["sha256"]:
            raise ValueError(f"Checksum mismatch: {rel}")
    counts={k:v["rows"] for k,v in manifest["buckets"].items()}
    report=dict(ready=True,verified_shards=len(manifest["files"]),counts=counts,zero_source_rows=len(rows),
                zero_verified_rows=subset["rows"],exclusions=dict(Counter(r["reason"] for r in exclusions)),
                validation_policy="Original three held-out trace buckets preserved; zero added to train only.",
                zero_policy="Fresh schema/question-only generation; format and SQL parse checked; no MySQL result-agreement requirement.")
    manifest.update(zero_job=job,zero_recovered=len(retries),trace_manifest_sha256=digest(old/"manifest.json"),
                    thresholds=dict(manifest["thresholds"],zero=0),zero_exclusions=report["exclusions"])
    (release/"zero-exclusions.json").write_text(json.dumps(exclusions))
    (release/"verification.json").write_text(json.dumps(report,indent=2))
    tmp=release/"manifest.tmp"
    tmp.write_text(json.dumps(manifest,indent=2))
    tmp.replace(release/"manifest.json")
    data.commit()
    print(json.dumps(report),flush=True)
    return report
