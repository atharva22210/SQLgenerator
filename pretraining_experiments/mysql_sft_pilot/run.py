"""Run the fixed panel before and after answer-only fine-tuning on Modal."""
import json
from pathlib import Path
import random

import modal
from training.config import image, volume, wandb_secret

app = modal.App("sqlgen-mysql-sft-pilot")
BASE = "/vol/checkpoints/pretraining_experiments/data_mixture/sweep-e8543a457099/sql-doc-40/latest.pt"
SEED = 419


def batch(rows, tokenizer, device):
    """Return [batch,time] inputs and labels. Right padding cannot affect earlier tokens."""
    import torch
    sequences, targets = [], []
    for row in rows:
        prefix = tokenizer.encode(row["prompt"], add_special_tokens=False)
        answer = tokenizer.encode(row["reference"] + "\n</sql>", add_special_tokens=False)
        answer.append(tokenizer.eos_token_id)
        sequences.append(torch.tensor(prefix + answer))
        # Transformer shifts labels internally. The last prompt position predicts the first SQL ID.
        targets.append(torch.tensor([-100] * len(prefix) + answer))
    pad = torch.nn.utils.rnn.pad_sequence
    return (pad(sequences, batch_first=True, padding_value=tokenizer.eos_token_id).to(device),
            pad(targets, batch_first=True, padding_value=-100).to(device))


@app.function(image=image, gpu="A10", memory=16384, timeout=850, max_containers=1,
              volumes={"/vol": volume}, secrets=[wandb_secret])
def stage(name, panel, run_id):
    """Each stage independently loads BASE. Only debug and full update the weights."""
    import torch
    import wandb
    from transformers import AutoTokenizer
    from model.transformer_35m import Transformer, TransformerConfig
    from training.config import _tokenizer_path
    from data.prepare_pretrain_data import tokenizer_fingerprint
    from pretraining_experiments.sql_generation_eval.evaluate import greedy_completion

    if name not in {"baseline", "debug", "full"}:
        raise ValueError(name)
    tokenizer = AutoTokenizer.from_pretrained(_tokenizer_path(), local_files_only=True)
    state = torch.load(BASE, map_location="cpu", weights_only=True, mmap=True)
    assert tokenizer_fingerprint(tokenizer) == state["dataset_identity"]["tokenizer_sha256"]
    torch.manual_seed(SEED)
    model = Transformer(TransformerConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    model.cuda()
    del state
    rng = random.Random(SEED)
    rows = panel["debug"] if name == "debug" else panel["train"]
    epochs = {"baseline": 0, "debug": 40, "full": 2}[name]
    tracker = wandb.init(project="SQLGen-MySQL-SFT-Pilot", group=run_id, name=name,
                         config=dict(base=BASE, epochs=epochs, seed=SEED, batch=8,
                                     lr=0.0002, weight_decay=0, generation_limit=160))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0002, weight_decay=0)
    step = 0
    for epoch in range(epochs):
        rng.shuffle(rows)
        model.train()
        for start in range(0, len(rows), 8):
            ids, labels = batch(rows[start:start+8], tokenizer, "cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(ids, labels, loss_chunk_size=64)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step == 1 or step % 10 == 0:
                tracker.log({"train/answer_loss": loss.item(), "epoch": epoch+1}, step=step)
    if epochs:
        dest = Path("/vol/checkpoints/mysql_sft_pilot") / run_id / (name + ".pt")
        dest.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=model.state_dict(), model_config=vars(model.config),
                        base=BASE, step=step), dest)
        volume.commit()
    model.eval()
    output = []
    for split in (["debug","dev"] if name == "baseline" else
                  ["debug"] if name == "debug" else ["dev"]):
        for row in panel[split]:
            ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
            result = greedy_completion(model, tokenizer, ids, 160, "cuda")
            output.append(dict(index=row["index"], split=split, **result))
    tracker.summary["closed_fraction"] = sum(r["stop_reason"] == "closing_tag" for r in output)/len(output)
    link = tracker.url
    tracker.finish()
    return dict(rows=output, wandb=link, updates=step)


@app.local_entrypoint()
def main(panel: str, output: str, name: str, run_id: str):
    """Write a fresh JSON file containing the exact generations used for scoring."""
    path = Path(output)
    if path.exists():
        raise FileExistsError(path)
    data = json.loads(Path(panel).read_text())
    result = stage.remote(name, data, run_id)
    path.write_text(json.dumps(result, indent=2))


@app.function(image=image, timeout=120, secrets=[wandb_secret])
def verify_history(url):
    """Read the uploaded chart series on CPU, independent of the training process."""
    import wandb
    path = url.split("/runs/")
    entity, project = path[0].rstrip("/").split("/")[-2:]
    run = wandb.Api().run(f"{entity}/{project}/{path[1]}")
    history = list(run.scan_history(keys=["_step", "train/answer_loss"]))
    if len(history) < 2:
        raise RuntimeError("Training loss series is absent or incomplete")
    return dict(points=len(history), first=history[0], last=history[-1])


@app.local_entrypoint()
def verify(predictions: str):
    result = json.loads(Path(predictions).read_text())
    print(json.dumps(verify_history.remote(result["wandb"])))
