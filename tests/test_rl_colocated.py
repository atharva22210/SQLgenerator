"""Exercise the 1F scheduling and streamed reward associations without a GPU."""
from collections import Counter
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.plan import BUDGETS, panels
from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.stream import generate


class ColocatedTest(TestCase):
    def test_disjoint_budget_balanced_panels(self):
        rows = [dict(example_id=i, source='shop_sql' if i < 150 else 'unused_filtered_gretel',
                     prompt_variants={b: dict(prompt_ids=[i]) for b in BUDGETS}) for i in range(800)]
        batches = panels(rows)
        self.assertEqual(batches, panels(rows))
        self.assertEqual(len({p['seed'] for batch in batches for p in batch}), 640)
        self.assertEqual(len({p['example'] for batch in batches for p in batch}), 640)
        for batch in batches:
            self.assertEqual(Counter(g['budget'] for g in batch), dict.fromkeys(BUDGETS,16))

    def test_streamed_deltas_and_out_of_order_rewards(self):
        groups = [dict(ids=[1], example=i, budget='low', seed=i) for i in range(5)]
        steps = []
        for final in (False, True):
            outputs = []
            for i in reversed(range(5)):
                parts = []
                for j in reversed(range(8)):
                    token = 0 if final else i*8+j+1
                    parts.append(NS(token_ids=[token], logprobs=[{token:NS(logprob=-token)}],
                                    finish_reason='stop' if final else None, index=j))
                outputs.append(NS(request_id=str(i), outputs=parts))
            steps.append(outputs)
        engine = NS(has_unfinished_requests=lambda: bool(steps), step=lambda: steps.pop(0),
                    add_request=lambda *args: None)
        sizes = []

        def verify(chunk):
            sizes.append(len(chunk))
            return [dict(key=k, reward=ids[0]%2) for k, _, _, ids in reversed(chunk)], .05

        modules = {'vllm': NS(SamplingParams=NS),
                   'vllm.sampling_params': NS(RequestOutputKind=NS(DELTA='delta'))}
        with patch.dict('sys.modules',modules):
            result = generate(NS(llm_engine=engine), groups, 7, NS(remote=verify))
        self.assertEqual(sizes,[32,8])
        self.assertEqual(result['policy_version'],7)
        for i,g in enumerate(groups):
            for j,a in enumerate(g['answers']):
                token = i*8+j+1
                self.assertEqual((a['ids'],a['old'],a['reward']),([token,0],[-token,0],token%2))

    def test_caps_keep_completed_sql_and_distinguish_outages(self):
        from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.judgments import classify
        from RL.infrastructure_selection.part_b_rl_profiling.exp_1f_colocated_rl.plan import CAPS, verified_groups
        self.assertEqual(list(CAPS.values()), [256,311,335,768])
        correct = dict(reward=1, failure_reason=None)
        self.assertEqual(classify('SELECT 1', True, correct)[0], 0)
        self.assertEqual(classify('<sql>SELECT 1</sql>', True, correct)[0], 1)
        outage = dict(reward=None, failure_reason='server_down')
        self.assertIsNone(classify('<sql>SELECT 1</sql>', True, outage)[0])
        scored = dict(answers=[correct, dict(reward=0)])
        self.assertEqual(verified_groups([scored, dict(answers=[outage,correct])]), [scored])

    def test_track_recovered_attempts(self):
        from RL.verifier.service import Verifier, InfrastructureError
        v = object.__new__(Verifier)
        trace = {}
        with patch.object(v, '_execute', side_effect=[InfrastructureError('disconnect'), 1]):
            self.assertEqual(v._retry_execute({}, 'SELECT 1', trace), 1)
        self.assertEqual(trace, {'retry_reason':'disconnect'})

    def test_parser_fallback_records_replayed_answers_and_preserves_unknown(self):
        from unittest.mock import Mock
        from RL.external_source_profile.final_business.profile import guarded_batch
        error = AttributeError("'NoneType' object has no attribute 'error_messages'")
        engine = Mock()
        engine.verify_batch.side_effect = error
        engine.verify_one.side_effect = [dict(reward=1), error]
        items = [dict(example_id='x',rollout_id=i) for i in range(2)]
        results = guarded_batch(engine,items,'train',trace_retries=True)
        self.assertEqual([r['reward'] for r in results], [1,None])
        self.assertTrue(all(r['parser_replay'] for r in results))
