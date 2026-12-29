"""1E.3 · Benchmark a single saved update, never chaining policy changes."""
import json
from pathlib import Path
import time

import modal
from training.config import image
from RL.baseline_goldilocks.common import volume, CHECKPOINT, digest
from RL.external_source_profile.settings import EXPECTED_CHECKPOINT_SHA
from ..exp_1e2_grpo_correctness.smoke import OUT

app = modal.App('sqlgen-1e3-trainer-profile')


class Timeline:
    """Record consecutive stream boundaries without synchronizing every kernel."""
    def __init__(self):
        self.events = []
        self.mark('Start')

    def mark(self, name):
        """Label the elapsed interval ending here. Includes host dispatch gaps."""
        import torch
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((name, event))

    def seconds(self):
        """Aggregate intervals by stage after the caller synchronizes the GPU."""
        from collections import Counter
        totals = Counter()
        for (_, start), (name, end) in zip(self.events, self.events[1:]):
            totals[name] += start.elapsed_time(end)/1000
        return dict(totals)


@app.function(image=image.add_local_python_source('RL'), volumes={'/vol': volume},
              gpu='A10', memory=16384, cpu=(2, 4), timeout=480, scaledown_window=2, retries=0)
def benchmark():
    """Return warm measurements from matched replays and comparisons to size eight."""
    import copy
    import gc
    import torch
    from model.transformer_35m import Transformer, TransformerConfig
    from ..exp_1e2_grpo_correctness.trainer import GRPOConfig, update

    volume.reload()
    path = OUT/'batch.json'
    batch = json.loads(path.read_text())
    if digest(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA or batch['checkpoint'] != EXPECTED_CHECKPOINT_SHA:
        raise ValueError('Wrong policy')
    state = torch.load(CHECKPOINT, weights_only=True, map_location='cpu', mmap=True)
    ref = Transformer(TransformerConfig(**state['model_config']))
    ref.load_state_dict(state['model'])
    ref.cuda().eval().requires_grad_(False)
    model = copy.deepcopy(ref).requires_grad_(True)
    results = []
    anchor = None

    def replay(size, bucket, profile):
        nonlocal anchor
        # Reset policy and Adam moments before each update. Setup is outside timing.
        model.zero_grad(set_to_none=True)
        model.load_state_dict(ref.state_dict())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0.)
        cfg = GRPOConfig(micro_batch_size=size, grad_accum_steps=512//size, bucket=bucket)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        timeline = Timeline() if profile else None
        metrics = update(model, ref, opt, batch['groups'], cfg, 1, timeline.mark if profile else None)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        peak = torch.cuda.max_memory_allocated()/2**30
        # Compare all accumulated gradients outside timing, not just their norms.
        grad = torch.cat([p.grad.flatten() for p in model.parameters()])
        if anchor is None:
            anchor = grad.clone()
        return dict(size=size, bucket=bucket, wall=elapsed, gib=peak, metrics=metrics,
                    cosine=float(torch.nn.functional.cosine_similarity(grad, anchor, dim=0)),
                    relative_error=float((grad-anchor).norm()/anchor.norm()),
                    stages=timeline.seconds() if profile else {})

    warm = replay(8, False, False)
    plans = [(n, b) for n in (8,16,32,64,128) for b in (False,True)]
    failed = []
    for phase in ('profile', 'forward', 'reverse'):
        for size, bucket in (reversed(plans) if phase == 'reverse' else plans):
            if (size, bucket) in failed:
                continue
            try:
                row = replay(size, bucket, phase=='profile')
                results.append(dict(row, phase=phase))
                print(phase, size, bucket, row['wall'], row['gib'], row['cosine'], flush=True)
            except torch.cuda.OutOfMemoryError:
                failed.append((size,bucket))
            if (size,bucket) in failed:
                model.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
    return dict(device=torch.cuda.get_device_name(), batch=digest(path), warm=warm,
                runs=results, oom=failed)


@app.local_entrypoint()
def main():
    """Keep raw timings locally so no further GPU call is needed for plotting."""
    folder = Path('artifacts/rl/1e3')/str(time.time_ns())
    folder.mkdir(parents=True)
    data = benchmark.remote()
    (folder/'results.json').write_text(json.dumps(data, allow_nan=False))
    print(folder, data['oom'])
