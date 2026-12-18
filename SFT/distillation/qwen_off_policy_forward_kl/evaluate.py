"""Batched greedy evaluation on the existing paired MySQL panel."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import time

import modal

FULL_SFT_PANEL = "/vol/sft/evaluations/qwen-c200-zero-8m-val-576-v2"
FULL_SFT_COUNTS = {"zero": 576, "low": 1343, "medium": 973, "high": 745}
FULL_SFT_CAPS = {"zero": 0, "low": 55, "medium": 79, "high": 512}

app = modal.App("sqlgen-qwen-forward-kl-eval")
volume = modal.Volume.from_name("sqlgen-sft-data")
cache = modal.Volume.from_name("sqlgen-qwen-teacher-cache")
image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("vllm==0.11.0", "transformers==4.56.2")
         .env({"HF_HUB_OFFLINE": "1", "VLLM_USAGE_STATS": "0"}))


def archived_sql_fixtures(fixtures):
    """Add scorer metadata while preserving every archived SQL fixture."""
    if Counter(row["budget"] for row in fixtures) != FULL_SFT_COUNTS:
        raise ValueError("The archived SFT evaluation no longer matches its budget counts")
    if len({row["index"] for row in fixtures}) != len(fixtures):
        raise ValueError("The archived SFT evaluation has duplicate indices")
    # The original SFT scorer has no kind/id/caps columns. Use the saved index
    # with a stable namespace so paired evaluation retains those same fixtures.
    return [dict(row, kind="sql", id=f'sft-sql:{row["index"]}', caps=FULL_SFT_CAPS)
            for row in fixtures]


@app.function(image=image, volumes={"/vol": volume, "/cache": cache},
              gpu="L4", cpu=4, memory=16384, timeout=14400, scaledown_window=2)
def generate(name, checkpoint, panel_path, system_instruction, panel_size=0):
    """Write decoded Qwen responses while retaining the common fixture order."""
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    started = time.perf_counter()
    volume.reload()
    cache.reload()
    out = Path("/vol/sft/evaluations") / name
    out.mkdir(parents=True, exist_ok=True)
    complete = out / "generation-summary.json"
    if complete.exists():
        return json.loads(complete.read_text())
    panel = Path(panel_path)
    raw_prompts = json.loads((panel / "prompts.json").read_text())
    fixtures = json.loads((panel / "fixtures.json").read_text())
    if len(raw_prompts) != len(fixtures):
        raise ValueError("Prompt and fixture counts differ")
    if panel_path == FULL_SFT_PANEL:
        if panel_size:
            raise ValueError("Use the complete archived SFT evaluation")
        fixtures = archived_sql_fixtures(fixtures)
    native = Tokenizer.from_file("/vol/sft/sft-prep-20261206-v1/tokenizer/tokenizer.json")
    qwen = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    user_rows = []
    for ids, fixture in zip(raw_prompts, fixtures, strict=True):
        text = native.decode(ids, skip_special_tokens=False)
        prefix, suffix = "User:\n", "\n\nAssistant:\n"
        if not text.startswith(prefix) or not text.endswith(suffix) or fixture.get("response_prefix"):
            raise ValueError("Expected an unprefilled frozen evaluation prompt")
        user_rows.append(text[len(prefix):-len(suffix)])
    if panel_size:
        # Use the same held-out question/schema/fixture at every budget, adding
        # a medium request to the existing zero, low, and high panel.
        zero_rows = [(fixture, user) for fixture, user in zip(fixtures, user_rows, strict=True)
                     if fixture["kind"] == "sql" and fixture["budget"] == "zero"]
        chosen = sorted(zero_rows, key=lambda row: hashlib.sha256(row[0]["id"].encode()).hexdigest())
        fixtures, user_rows = [], []
        for source, user in chosen[:panel_size]:
            rest = user.split("\n", 1)[1]
            for budget in ("zero", "low", "medium", "high"):
                cap = source["caps"][budget]
                limit = "no thinking block" if budget == "zero" else f"at most {cap} reasoning tokens"
                user_rows.append(f"Thinking budget: {budget} ({limit}).\n" + rest)
                fixtures.append(dict(source, id=f'sql:{source["source_id"]}:{budget}',
                                     index=len(fixtures), budget=budget))
    prompts = []
    for user in user_rows:
        messages = [{"role": "user", "content": user}]
        if system_instruction is not None:
            messages.insert(0, {"role": "system", "content": system_instruction})
        prompts.append(dict(prompt_token_ids=qwen.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True)))
    context = max(4096, max(len(p["prompt_token_ids"]) for p in prompts) + 1536)
    engine = LLM(model=checkpoint, dtype="bfloat16", max_model_len=context,
                 generation_config="vllm", max_num_seqs=64, gpu_memory_utilization=.65)
    params = SamplingParams(temperature=0, max_tokens=1536,
                            stop_token_ids=[qwen.eos_token_id], skip_special_tokens=True)
    (out / "fixtures.json").write_text(json.dumps(fixtures))
    output_tokens = 0
    for start in range(0, len(prompts), 256):
        path = out / f"generations-{start}.json"
        if not path.exists():
            results = engine.generate(prompts[start:start + 256], params, use_tqdm=False)
            rows = [dict(text=r.outputs[0].text, finish_reason=r.outputs[0].finish_reason,
                         output_tokens=len(r.outputs[0].token_ids)) for r in results]
            temporary = path.with_suffix(".writing")
            temporary.write_text(json.dumps(rows))
            temporary.replace(path)
            volume.commit()
        output_tokens += sum(row["output_tokens"] for row in json.loads(path.read_text()))
        print(f"Generated {min(start + 256, len(prompts))}/{len(prompts)}", flush=True)
    report = dict(checkpoint=checkpoint, prompts=len(prompts), panel_path=panel_path,
                  prompt_sha256=hashlib.sha256((panel / "prompts.json").read_bytes()).hexdigest(),
                  fixture_sha256=hashlib.sha256((panel / "fixtures.json").read_bytes()).hexdigest(),
                  output_tokens=output_tokens,
                  seconds=time.perf_counter() - started)
    complete.write_text(json.dumps(report))
    volume.commit()
    return report
