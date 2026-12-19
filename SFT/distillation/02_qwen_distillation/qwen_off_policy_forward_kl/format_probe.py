import json
import modal
from SFT.distillation.qwen_off_policy_forward_kl import run

app = modal.App("sqlgen-qwen-forward-format-probe")

@app.function(image=run.recipe.image, volumes=run.VOLUMES, gpu="L40S", cpu=4,
              memory=24576, timeout=300, scaledown_window=2)
def probe():
    import math
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import snapshot_download

    run.recipe.cache.reload()
    run.recipe.volume.reload()
    _, rows = run.recipe.load_sampler(run.D2Config())
    native = Tokenizer.from_file(str(run.recipe.shared.ROOT.parent / "tokenizer/tokenizer.json"))
    models = [
        ("teacher", snapshot_download(run.TEACHER, revision=run.TEACHER_REVISION,
                                     cache_dir=run.CACHE, local_files_only=True)),
        ("starting_student", snapshot_download(run.STUDENT, revision=run.STUDENT_REVISION,
                                             cache_dir=run.CACHE, local_files_only=True)),
        ("trained_student", str(run.ROOT / "qwen-forward-kl-2m-v1/model")),
    ]
    qwen = AutoTokenizer.from_pretrained(models[0][1], local_files_only=True)

    @torch.inference_mode()
    def score(model, prefix, target):
        ids = torch.tensor([prefix + target], device="cuda")
        logits = model(input_ids=ids, use_cache=False).logits[0, len(prefix)-1:-1, :len(qwen)].float()
        lp = logits.log_softmax(-1)
        scores = lp[torch.arange(len(target), device="cuda"), ids[0, -len(target):]]
        ranked = lp[0].topk(3).indices.tolist()
        return dict(path_prob=math.exp(scores.sum().item()), first_prob=scores[0].exp().item(),
                    top=[qwen.convert_ids_to_tokens(i) for i in ranked])

    details = []
    for name, path in models:
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
        for row in rows:
            if row["kind"] != "sql":
                continue
            start = row["assistant_spans"][0]["start"]
            user = run.user_text(native, row["input_ids"][:start])
            prefix = run.prompt_ids(qwen, user, run.TEACHER_SYSTEM)
            target = qwen.encode(f'<budget>{row["budget"]}</budget>', add_special_tokens=False)
            alternate = qwen.encode('<sql>', add_special_tokens=False)
            details.append(dict(model=name, budget=row["budget"], example=str(row["example_id"]),
                                budget_tag=score(model, prefix, target), direct_sql=score(model, prefix, alternate)))
        del model
    out = run.ROOT / "qwen-forward-kl-2m-v1/format-probe.json"
    run.write_json(out, details)
    run.recipe.volume.commit()
    return details

@app.local_entrypoint()
def main():
    call = probe.spawn()
    print(call.object_id)
