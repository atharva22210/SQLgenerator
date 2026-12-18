"""Student response sampling and exact rollout token boundaries."""

ROLLOUT_BATCH = 8
MAX_NEW_TOKENS = 512
TEMPERATURE = 1.0


def response_tokens(ids: list[int], eos: int) -> tuple[list[int], bool]:
    """Keep the generated EOS exactly once and discard rectangular batch padding."""
    if eos in ids:
        return ids[:ids.index(eos) + 1], False
    if len(ids) != MAX_NEW_TOKENS:
        raise ValueError("A rollout stopped without EOS or reaching the token cap")
    return ids, True


def sample_responses(student, tokenizer, prompts: list[list[int]]) -> list[tuple[list[int], bool]]:
    """Sample one continuation per left-padded prompt without changing weights."""
    import torch

    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    width = max(map(len, prompts))
    input_ids = torch.tensor([[pad_id] * (width - len(ids)) + ids for ids in prompts], device="cuda")
    mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in prompts], device="cuda")
    was_training = student.training
    student.eval()
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = student.generate(
                input_ids=input_ids, attention_mask=mask, do_sample=True, temperature=TEMPERATURE,
                top_p=1.0, top_k=0, max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=pad_id, eos_token_id=eos_id,
                suppress_tokens=list(range(len(tokenizer), student.config.vocab_size)),
            )
        continuations = output[:, width:].tolist()
        return [response_tokens(ids, eos_id) for ids in continuations]
    finally:
        student.train(was_training)
