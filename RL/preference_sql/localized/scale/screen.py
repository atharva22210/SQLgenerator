"""Native verification of minimally edited, model-generated near misses."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from RL.baseline_goldilocks.common import TOKENIZER, volume
from RL.balanced_opd.dataset import REASONING_CAPS
from RL.verifier.launch import image
from .settings import MOUNT, PAYLOAD, lane_index

app = modal.App('sqlgen-localized-dpo-1000-mysql')


@app.cls(image=image.add_local_file(str(PAYLOAD), str(MOUNT)),
         cpu=4, memory=8192, timeout=420, startup_timeout=900, retries=0,
         block_network=True, volumes={'/vol':volume}, scaledown_window=180, max_containers=8)
class ScreeningJudge:
    lane: int = modal.parameter()
    lanes: int = modal.parameter()
    wave: int = modal.parameter()
    limit: int = modal.parameter(default=0)

    @modal.enter()
    def setup(self):
        """Load the two fixtures for each case in this bounded mining lane."""
        from transformers import PreTrainedTokenizerFast
        from RL.verifier.service import Limits, Verifier
        from RL.verifier.policy import equal, typed_row

        volume.reload()
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(TOKENIZER,local_files_only=True)
        raw = MOUNT.read_bytes()
        bundle = json.loads(raw)
        panel = [r for r in bundle['prompts']
                 if r['wave'] == self.wave and lane_index(r['example'],self.lanes) == self.lane]
        if self.limit:
            panel = panel[:self.limit]
        ids = {r['example'] for r in panel}
        self.cases = {r['example_id']:r for r in bundle['rows'] if r['example_id'] in ids}
        twins = [r for r in bundle['alternates'] if r['example_id'].removesuffix(':alt') in ids]
        rows = list(self.cases.values()) + twins
        self.scratch = TemporaryDirectory()
        self.engine = Verifier(rows,Path(self.scratch.name),Limits(workers=6,max_rows=1000))
        self.active = set(ids)
        excluded = {}
        for row in rows:
            eid = row['example_id']
            ref = self.engine.references.get(('train',eid))
            oracle_rows = row['expected']
            oracle = dict(columns=len(oracle_rows[0]) if oracle_rows else ref['result']['columns'] if ref else 0,
                          rows=[typed_row(tuple(r)) for r in oracle_rows])
            if ref is None or not equal(oracle,ref['result'],ref['ordered'],ref['order_indices']):
                excluded[eid] = self.engine.unavailable.get(('train',eid),'native_oracle_mismatch')
                self.active.discard(eid.removesuffix(':alt'))
        self.receipt = dict(candidate_sha256=sha256(raw).hexdigest(), planned=len(ids), active=len(self.active),
                            excluded=excluded, fixtures=len(self.engine.fixtures), mysql=self.engine.mysql_version)
        print('SCALE_NATIVE',self.wave,self.lane,len(self.active),len(ids),dict(Counter(excluded.values())),flush=True)

    @modal.method()
    def ready(self):
        return self.receipt

    @modal.method()
    def screen(self, groups):
        """Pre-screen cheaply, run both branches twice, and keep one per query."""
        from sqlglot.errors import SqlglotError
        from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.reward import judge_records
        from RL.preference_sql.contrast.pairing import unscored_pair
        from RL.preference_sql.localized.pairs import edit_pair
        from SFT.sql_finetuning.qwen_sft.completion import score_completion

        tokenizer = self.tokenizer.backend_tokenizer
        by_example = {}
        choices = []
        stats = Counter(groups=len(groups),samples=sum(len(g['answers']) for g in groups))
        for group in groups:
            eid = group['example']
            if eid not in self.active:
                continue
            seen = set()
            local = []
            for i, attempt in enumerate(group['answers']):
                ids = attempt['ids']
                if not ids or ids[-1] != 0 or tuple(ids) in seen:
                    continue
                seen.add(tuple(ids))
                try:
                    text = tokenizer.decode(ids[:-1],skip_special_tokens=False)
                    verdict = score_completion(text,group['budget'],'sql','eos',self.tokenizer,budget_caps=REASONING_CAPS)
                    answer = dict(attempt,draw=i,truncated=False,adherent=verdict['length_adherent'],
                                  formatted=verdict['format_adherent'])
                    initial = unscored_pair(tokenizer,self.cases[eid],group,answer)
                    pair = edit_pair(initial,tokenizer) if initial else None
                except (ValueError,SqlglotError,AttributeError,RecursionError):
                    continue
                if pair:
                    pair['reasoning_tokens'] = verdict['thinking_tokens']
                    local.append(pair)
            # Prioritize authentic free completions over targeted ones, then
            # favor the pair with fewer changed tokens for this question.
            local.sort(key=lambda r:(r['sample_mode']!='free',
                                     sum(b-a for a,b in r['decision_spans'].values()),
                                     -r['similarity'],r['rank_source']))
            choices.extend(local[:3])

        grades = []
        for offset in range(0,len(choices),16):
            pairs = choices[offset:offset+16]
            requests = [(i, row['example_id'], row['budget'], row[k+'_ids'])
                        for i,(row,k) in enumerate((r,s) for r in pairs for s in ('chosen','rejected'))]
            first,_ = judge_records(self.engine,self.tokenizer,requests,'train')
            second,_ = judge_records(self.engine,self.tokenizer,
                                     [(i,e+':alt',b,t) for i,e,b,t in requests],'train')
            grades.extend((a,b) for a,b in zip(first,second,strict=True))
        stats['native_screened_pairs'] = len(choices)
        for i,pair in enumerate(choices):
            chosen,rejected = grades[2*i:2*i+2]
            bad = [r['reward'] for r in rejected]
            reasons = [r['reason'] for r in rejected]
            if ([r['reward'] for r in chosen] == [1,1] and bad in ([0,0],[0,1],[1,0])
                    and all(reason in (None,'execution_result_mismatch') for reason in reasons)
                    and 'execution_result_mismatch' in reasons):
                pair['fixture_rewards'] = bad
                pair['native_proof'] = dict(chosen=[1,1],rejected=bad,rejected_reasons=reasons)
                by_example.setdefault(pair['example_id'],pair)
        stats['native_accepted_pairs'] = len(by_example)
        return list(by_example.values()),dict(stats)

    @modal.exit()
    def close(self):
        if hasattr(self,'engine'):
            self.engine.close()
        if hasattr(self,'scratch'):
            self.scratch.cleanup()
