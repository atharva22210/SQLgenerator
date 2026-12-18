"""GPU sampling for the original and hint-assisted prompts."""
from functools import lru_cache
import time

import modal

from .artifacts import ASSISTANT, EXPORT, MAX_NEW, ROOT, SEED, TOKENIZER, USER, read, save, selection_key
from .prompt import assemble_explained_answer, explanation_message, retry_message, sql_repair_message

app = modal.App("sqlgen-50m-hint-rollouts")
volume = modal.Volume.from_name("sqlgen-sft-data")
VOLUMES = {"/vol": volume}
image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("vllm==0.11.0", "transformers==4.56.2")
         .env({"VLLM_USAGE_STATS": "0", "VLLM_USE_V1": "1", "HF_HUB_OFFLINE": "1"})
         .add_local_python_source("SFT.distillation.self_distillation"))

@app.function(name="sample_self_distillation", image=image,
              volumes=VOLUMES, gpu="A10", cpu=4, memory=16384, timeout=1800, scaledown_window=2)
def generate(label, stage):
    """Generate one deterministic seeded sample per eligible prompt."""
    volume.reload()
    return _generate(label, stage, _load_engine)


@app.function(image=image, volumes=VOLUMES, gpu="A10", cpu=4, memory=16384,
              timeout=1800, scaledown_window=2)
def generate_first_samples(labels):
    """Sample independent contexts in sequence on one GPU with one model load."""
    volume.reload()
    engine = lru_cache(maxsize=1)(_load_engine)
    return {label: _generate(label, "first", engine)["seconds"] for label in labels}


def _load_engine(limit, head_dim):
    import os
    from vllm import LLM

    if head_dim not in (32, 64, 96, 128, 160, 192, 224, 256):
        os.environ["VLLM_ATTENTION_BACKEND"] = "FLEX_ATTENTION"
    return LLM(model=str(EXPORT / "model"), skip_tokenizer_init=True, dtype="bfloat16",
               max_model_len=limit, max_num_seqs=32, block_size=16,
               num_gpu_blocks_override=4096, max_num_batched_tokens=4096,
               gpu_memory_utilization=.5, enforce_eager=True, seed=SEED,
               enable_prefix_caching=False, generation_config="vllm")


def _generate(label, stage, load_engine):
    from tokenizers import Tokenizer
    from vllm import SamplingParams

    out = ROOT / label
    path = out / f"{stage}-generation.json"
    if path.exists():
        return read(path)
    start = time.perf_counter()
    tok = Tokenizer.from_file(str(TOKENIZER))
    panel = read(out / "panel.json")
    failed, verified = {}, {}
    if stage in ("retry", "unhinted", "third", "sql-first", "explain"):
        failed = {r["id"]: r for r in read(out / "first-scored.json") if r["outcome"] != "accepted"}
        panel = [r for r in panel if r["id"] in failed]
    elif stage != "first":
        raise ValueError("Unknown generation stage")
    if stage == "third":
        second = {r["id"]: r for r in read(out / "unhinted-scored.json")}
        if set(second) != set(failed):
            raise ValueError("Expected a plain second attempt on each first-pass failure")
        panel = [r for r in panel if second[r["id"]]["outcome"] != "accepted"]
    if stage == "explain":
        verified = {r["id"]: r["quality"]["generated_sql"] for r in read(out / "sql-first-scored.json")
                    if r["stop"] == "stop" and r["verdict"].get("equal")}
        panel = [r for r in panel if r["id"] in verified]
    config = read(EXPORT / "model/config.json")
    limit = config["max_position_embeddings"]
    prompts, params, queued, rows = [], [], [], []
    for row in panel:
        ids = row["prompt_ids"]
        if stage == "retry":
            old = failed[row["id"]]
            # Only the supplied failed answer can be shortened, never the
            # original budget, schema, question, or feedback.
            old_answer = tok.decode(old["ids"][:MAX_NEW], skip_special_tokens=False)
            message = retry_message(row["user"], old_answer, row["budget"], old["outcome"],
                                    row["reference"], old["error"], old["quality"])
            ids = tok.encode(USER + message + ASSISTANT, add_special_tokens=False).ids
            if len(ids) + MAX_NEW > limit:
                message = retry_message(row["user"], old_answer[:256], row["budget"], old["outcome"],
                                        row["reference"], old["error"], old["quality"])
                ids = tok.encode(USER + message + ASSISTANT, add_special_tokens=False).ids
        max_tokens = MAX_NEW
        stop_ids = [0]
        if stage == "sql-first":
            old = failed[row["id"]]
            message = sql_repair_message(row["user"], old["quality"]["generated_sql"],
                                         old["outcome"], row["reference"], old["error"])
            ids = tok.encode(USER + message + ASSISTANT + "<budget>zero</budget>\n<sql>\n",
                             add_special_tokens=False).ids
            stop_ids.append(tok.token_to_id("</sql>"))
        elif stage == "explain":
            query = verified[row["id"]]
            if row["budget"] == "zero":
                answer = assemble_explained_answer("zero", query, "")
                rows.append(dict(id=row["id"], ids=tok.encode(answer, add_special_tokens=False).ids,
                                 stop="stop"))
                continue
            message = explanation_message(row["user"], row["budget"], query)
            ids = tok.encode(USER + message + ASSISTANT + f'<budget>{row["budget"]}</budget>\n<think>\n',
                             add_special_tokens=False).ids
            # Allow a little room for the closing tag. The normal verifier,
            # not the decoding cutoff, decides whether the rationale fits.
            max_tokens = {"low": 55, "medium": 79, "high": 512}[row["budget"]] + 16
            stop_ids.extend(tok.token_to_id(tag) for tag in ("</think>", "<sql>"))
        if len(ids) + max_tokens > limit:
            raise ValueError(f"Prompt and fixed rollout limit exceed context for {row['id']}")
        # Share the retry seed across strategies, including the ordinary retry.
        seed_stage = "retry" if stage in ("unhinted", "sql-first") else stage
        seed = int.from_bytes(selection_key(f"{seed_stage}:{row['id']}")[:4], "little")
        prompts.append(dict(prompt_token_ids=ids))
        queued.append(row)
        params.append(SamplingParams(temperature=.8, top_p=.95, seed=seed,
                                     max_tokens=max_tokens, stop_token_ids=stop_ids, detokenize=False))
    if prompts:
        engine = load_engine(limit, config["head_dim"])
        for row, result in zip(queued, engine.generate(prompts, params, use_tqdm=False), strict=True):
            sample = result.outputs[0]
            ids = list(sample.token_ids)
            finish = sample.finish_reason
            if stage in ("sql-first", "explain"):
                # Build the required wrapper without asking the model to
                # regenerate verified SQL during the explanation step.
                closing_tags = ("</sql>",) if stage == "sql-first" else ("</think>", "<sql>")
                stop_at_end = {0, *(tok.token_to_id(tag) for tag in closing_tags)}
                content = ids[:-1] if ids and ids[-1] in stop_at_end else ids
                payload = tok.decode(content, skip_special_tokens=False).strip()
                try:
                    answer = (assemble_explained_answer("zero", payload, "") if stage == "sql-first" else
                              assemble_explained_answer(row["budget"], verified[row["id"]], payload))
                    ids = tok.encode(answer, add_special_tokens=False).ids
                except ValueError:
                    finish = "invalid_explanation"
            rows.append(dict(id=row["id"], ids=ids, stop=finish))
    result = dict(rows=rows, seconds=time.perf_counter()-start)
    save(path, result)
    volume.commit()
    print(f"{stage}: generated {len(rows)} answers", flush=True)
    return result
