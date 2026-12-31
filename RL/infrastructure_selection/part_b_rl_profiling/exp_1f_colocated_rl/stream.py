"""Collect vLLM deltas and feed completed responses to a serial CPU client."""
from concurrent.futures import ThreadPoolExecutor
import time


def generate(llm, groups, version, score, limit=1536, *, samples=8, wave=0,
             split='train', temperature=1.0):
    """Fill each prompt's answer slots, keeping identity across out-of-order finishes.

    Version labels the policy used for every completion. A missing scorer is
    allowed only for the short interface probe. A top-up uses a separate wave
    key under the same policy version. Temperature changes the sampling
    distribution. Non-default values are for inference-only probes until
    sampler and learner probabilities have been checked at that temperature.
    Timers use the GPU host clock.
    """
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    engine = llm.llm_engine
    start = time.monotonic()
    answers, queue, futures = {}, [], []
    def judge(batch):
        return score.remote(batch) if split == 'train' else score.remote(batch, split)

    for i, g in enumerate(groups):
        g['answers'] = [dict(ids=[], old=[]) for _ in range(samples)]
        options = SamplingParams(n=samples, seed=g['seed'], temperature=temperature, top_p=1., top_k=-1,
            max_tokens=min(limit[g['budget']] if isinstance(limit, dict) else limit,
                           4096-len(g['ids'])), stop_token_ids=[0], logprobs=5,
            detokenize=False, output_kind=RequestOutputKind.DELTA)
        engine.add_request(str(i), dict(prompt_token_ids=g['ids']), options)
    with ThreadPoolExecutor(max_workers=1) as client:
        while engine.has_unfinished_requests():
            for output in engine.step():
                i = int(output.request_id)
                g = groups[i]
                for part in output.outputs:
                    answer = g['answers'][part.index]
                    if 'finish' in answer:
                        raise ValueError('Repeated completion')
                    answer['ids'].extend(part.token_ids)
                    answer['old'].extend(step[t].logprob for t,step in
                                         zip(part.token_ids, part.logprobs, strict=True))
                    if part.finish_reason is None:
                        continue
                    key = f"{version}/{wave}/{i}/{part.index}" if wave else f"{version}/{i}/{part.index}"
                    answers[key] = answer
                    answer['finish'] = part.finish_reason
                    queue.append((key, g['example'], g['budget'], answer['ids']))
                    if len(answers) in (128, 256, 384, 512):
                        print('Rollout', version, 'completed', len(answers), 'seconds',
                              round(time.monotonic()-start, 2), flush=True)
                    if score is not None and len(queue)==32:
                        futures.append(client.submit(judge, queue))
                        queue = []
        generated = time.monotonic()
        if len(answers) != samples*len(groups):
            raise ValueError('Missing completion')
        if score is None:
            return len(answers), sum(len(a['ids']) for a in answers.values())
        if queue:
            futures.append(client.submit(judge, queue))
        seconds = 0.
        for future in futures:
            judged, duration = future.result()
            seconds += duration
            for item in judged:
                answers.pop(item['key']).update(item)
        if answers:
            raise ValueError('Missing judgments')
    return dict(generation_s=generated-start, wait_s=time.monotonic()-generated,
                verifier_s=seconds, policy_version=version)
