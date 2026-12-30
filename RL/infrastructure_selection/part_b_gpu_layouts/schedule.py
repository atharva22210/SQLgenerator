"""Schedule real updates with either zero or one policy version of lag."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic


def run_steps(batches, asynchronous, sample, learn, publish, record):
    """Pass whole rollout batches to the learner exactly once, in submission order.

    sample(batch, step, version) owns vLLM and returns a timing dictionary.
    learn(batch, step) owns the learner and returns update metrics. publish()
    copies weights only when both GPUs have finished. record(row) persists
    the completed step. Times share a clock so concurrent spans can be compared.
    """
    origin = monotonic()
    history = []

    def collect(step, version):
        start = monotonic()
        row = sample(batches[step-1], step, version)
        if row['policy_version'] != version:
            raise ValueError('Sampler used unexpected weights')
        row.update(sample_start_s=start-origin, sample_end_s=monotonic()-origin)
        return row

    def train(step):
        start = monotonic()
        stats = learn(batches[step-1], step)
        stats.update(train_start_s=start-origin, learner_end_s=monotonic()-origin)
        return stats

    pending = None
    with ThreadPoolExecutor(max_workers=1) as worker:
        for step in range(1, len(batches)+1):
            row = pending if pending is not None else collect(step, step-1)
            lag = step-1-row['policy_version']
            if lag != int(asynchronous and step > 1):
                raise ValueError('Invalid policy lag')
            future = worker.submit(train, step)
            # Batch two is written by version zero while update one is running.
            # The worker never mutates the sampler's weights or the next batch.
            pending = collect(step+1, step-1) if asynchronous and step < len(batches) else None
            row.update(future.result())
            if row['optimizer_update'] != step:
                raise ValueError('Learner cursor mismatch')
            if not lag and (abs(row['ratio_mean']-1) > .02 or row['outside_clip'] > .05):
                raise ValueError('Fresh-policy mismatch')
            before = monotonic()
            tensors = publish()
            if tensors != 123:
                raise ValueError('Incomplete weight transfer')
            row.update(refresh_s=monotonic()-before, tensors=tensors, lag=lag,
                       learner_version=step-1, publish_end_s=monotonic()-origin)
            history.append(row)
            record(history)
            row.update(logging_s=monotonic()-origin-row['publish_end_s'], end_s=monotonic()-origin)
    return history
