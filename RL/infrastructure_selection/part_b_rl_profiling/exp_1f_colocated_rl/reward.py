"""Persistent CPU verifier isolated from the GPU image and from external networking."""
import json
import time
import modal

from RL.baseline_goldilocks.common import TOKENIZER, volume
from RL.infrastructure_selection.part_a_inference.baseline import POOL
from RL.verifier.launch import image
from .plan import panels

app = modal.App('sqlgen-1f-reward')


@app.cls(image=image, volumes={'/vol':volume}, cpu=4, memory=8192, block_network=True,
         timeout=900, startup_timeout=900, max_containers=1, scaledown_window=600, retries=0)
class Judge:
    @modal.enter()
    def setup(self):
        """Load all selected training fixtures once, before reserving the A10."""
        from tempfile import TemporaryDirectory
        from transformers import PreTrainedTokenizerFast
        from RL.external_source_profile.final_business.export import frozen_rows
        from RL.verifier.service import Verifier, Limits
        start = time.monotonic()
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(TOKENIZER, local_files_only=True)
        plan = panels([json.loads(line) for line in POOL.read_text().splitlines()])
        ids = {g['example'] for batch in plan for g in batch}
        rows = [r for r in frozen_rows(ids) if r['verifier_split']=='train']
        self.cache = TemporaryDirectory()
        self.engine = Verifier(rows, self.cache.name, Limits(workers=4, max_rows=20000))
        if set(self.engine.references) != {('train', eid) for eid in ids}:
            raise ValueError('Incomplete reference coverage')
        self.seconds = time.monotonic()-start

    @modal.method()
    def ready(self):
        """Report measured startup separately from generation."""
        return self.seconds, len(self.engine.fixtures)

    @modal.method()
    def score(self, records):
        """Decode completed answers and return keyed rewards and private failure evidence."""
        return judge_records(self.engine, self.tokenizer, records, 'train')

    @modal.exit()
    def close(self):
        """Release MySQL and private scratch files when the app exits."""
        self.engine.close()
        self.cache.cleanup()


def judge_records(engine, tokenizer, records, split):
    """Score keyed (request ID, question ID, budget, token IDs) on one split.

    Return ordered verdicts and CPU seconds. Training and held-out evaluation
    must apply the same SQL, truncation and retry rules.
    """
    from SFT.sql_finetuning.qwen_sft.completion import score_completion
    from RL.external_source_profile.final_business.profile import guarded_batch
    from RL.external_source_profile.scoring import parseable
    from .judgments import classify

    start = time.monotonic()
    items, behavior = [], []
    for key, eid, budget, ids in records:
        text = tokenizer.decode(ids[:-1] if ids[-1]==0 else ids, skip_special_tokens=False)
        b = score_completion(text, budget, 'sql', 'eos' if ids[-1]==0 else 'limit',
                             tokenizer, budget_caps=dict(zero=0, low=55, medium=79, high=512))
        items.append(dict(example_id=eid, rollout_id=key, response=text))
        sql = b['generated_sql']
        behavior.append(dict(truncated=ids[-1]!=0, adherent=b['length_adherent'],
            formatted=b['format_adherent'], reasoning_tokens=b['thinking_tokens'],
            sql_tokens=len(tokenizer.encode(sql, add_special_tokens=False)) if sql else 0))
    results = guarded_batch(engine, items, split, trace_retries=True)
    for item, r, b in zip(items, results, behavior, strict=True):
        if any(item[k] != r[k] for k in ('rollout_id','example_id')):
            raise ValueError('Verifier identity mismatch')
        reward, reason = classify(item['response'], b['truncated'], r)
        if reward not in (0, 1, None):
            raise ValueError('Unexpected verifier output')
        try:
            parsed = parseable(item['response'])
        except (RecursionError, AttributeError):
            # This is a post-hoc diagnostic. It must not change the reward.
            parsed = False
        b.update(key=r['rollout_id'], reward=reward, reason=reason,
                 status=r['execution_status'], parser_replay=bool(r.get('parser_replay')),
                 retry=r.get('retry_reason') or ('parser_replay' if r.get('parser_replay') else None),
                 parseable=parsed)
        if reward is None or b['retry'] or b['truncated'] or r['execution_status']=='invalid':
            # Keep diagnostic text on the private volume only.
            b['diagnostic_sql'] = r.get('extracted_sql') or item['response']
    return behavior, time.monotonic()-start
