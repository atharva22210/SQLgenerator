"""Generate raw SFT answers for a frozen evaluation panel."""
import argparse
import json
from pathlib import Path

import torch

from model.transformer_35m import Transformer, TransformerConfig
from pretraining_experiments.sft_data_analysis.analyze import load_tokenizer
from pretraining_experiments.sft_data_analysis.messages import budget_request
from pretraining_experiments.sft_data_analysis.tokenize import prompt_ids


@torch.inference_mode()
def generate_completion(model, tokenizer, fixture, device, max_new_tokens):
    """Generate one SQL or abstention response from the visible schema and question.

    Reserve the whole output window up front. Keep generating after </sql>
    so an EOS and any unexpected trailing text can be scored independently.
    """
    prompt = (budget_request(fixture['budget'])
              + f"\n\nSchema:\n{fixture['schema']}\n\nQuestion:\n{fixture['question']}")
    ids = prompt_ids(tokenizer, [dict(role='user', content=prompt)])
    if max_new_tokens <= 0 or len(ids) + max_new_tokens > model.config.max_seq_len:
        raise ValueError(f"Fixture {fixture['index']} does not fit the generation window")
    context = torch.tensor([ids], dtype=torch.long, device=device)
    generated = []
    stop_reason = 'token_limit'
    for _ in range(max_new_tokens):
        context = model.generate(context, max_new_tokens=1)
        token = context[0, -1].item()
        if token == tokenizer.eos_token_id:
            stop_reason = 'eos'
            break
        generated.append(token)
    return dict(index=fixture['index'],
                completion=tokenizer.decode(generated, clean_up_tokenization_spaces=False),
                stop_reason=stop_reason)


def main():
    """Load a checkpoint with model/model_config and write one completion per row."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('panel', 'checkpoint', 'tokenizer', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-new-tokens', type=int, default=1536)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')
    fixtures = json.loads(args.panel.read_text())['rows']
    tokenizer = load_tokenizer(args.tokenizer)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    model = Transformer(TransformerConfig(**state['model_config']))
    model.load_state_dict(state['model'])
    del state
    model.to(args.device).eval()
    rows = [generate_completion(model, tokenizer, row, args.device, args.max_new_tokens)
            for row in fixtures]
    with args.output.open('x') as output:
        json.dump({'rows': rows}, output, indent=2)


if __name__ == '__main__':
    main()
