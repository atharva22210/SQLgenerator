import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from RL.full_cycle.evaluate_validation import score_panel

from RL.baseline_goldilocks.common import write_json
from RL.curriculum_grpo.profile import preserve
from RL.curriculum_grpo.compare import compare
from RL.curriculum_grpo.schedule import BUDGETS, batches, pair, scores_after
from RL.full_cycle.plan import collect_adaptive


def evidence(row, correct):
    return dict(row, answers=[dict(reward=int(i < correct)) for i in range(8)])


class CurriculumTests(unittest.TestCase):
    def test_checkpoint_shards_do_not_cross_contaminate(self):
        rows = [dict(example='q', budget=b, seed=i) for i, b in enumerate(BUDGETS)]
        plan = dict(held=rows, probe=rows[:1])

        def probe(llm, panel, score, step, check):
            records = [dict(evidence(r, step // 24), final_state='mixed') for r in panel]
            return dict(records=records, summary={})

        with tempfile.TemporaryDirectory() as tmp, patch('RL.full_cycle.evaluate_validation.volume'), \
                patch('RL.full_cycle.evaluate_validation.probe', side_effect=probe) as sampler:
            for step in (24, 48, 24):
                result = score_panel(None, plan, None, Path(tmp), lambda: None, step=step)
                self.assertEqual(result['pass_rates']['1'], (step // 24) / 8)
            self.assertEqual(sampler.call_count, 4)

    def test_recovery_is_paired_and_excludes_unresolved(self):
        keys = [('same', b) for b in BUDGETS]
        result = compare(dict(zip(keys, [0, 0, 1, None])),
                         dict(zip(keys, [0, 1, 0, 0])),
                         dict(zip(keys, [2, 1, 1, 8])))
        self.assertEqual(result['initial_zero'], 2)
        self.assertEqual(result['curriculum_only'], 1)
        self.assertEqual(result['adaptive']['lost'], 1)
        self.assertEqual(result['recovery_interval_pp'], [50., 50.])

    def test_cpu_refresh_ignores_unknowns_and_keeps_unseen_questions(self):
        rows = [evidence(dict(example='a'), i) for i in (2, 4, 8)]
        rows[-1]['answers'][0]['reward'] = None
        self.assertEqual(scores_after({'a': 0, 'b': 5}, rows), {'a': 3, 'b': 5})

    def test_fixed_eight_never_tops_up(self):
        def sample(groups, n, wave):
            self.assertEqual((n, wave), (8, 0))
            groups[0].update(evidence({}, 0))
            return {}
        groups, waves = collect_adaptive([{}], sample, lambda: None, maximum=8)
        self.assertEqual(len(waves), 1)
        self.assertEqual(groups[0]['initial_state'], 'all_wrong')

    def test_frozen_coverage_and_restart_inside_second_pass(self):
        rows = [dict(example=i, budget=b, seed=i+j*1481)
                for i in range(1481) for j, b in enumerate(BUDGETS)]
        plan = dict(batches=[rows])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def profile(panel, path):
                write_json(path, [evidence(r, r['example'] % 9) for r in panel])
            seen = []
            for step, batch in enumerate(batches(plan, root, 0, profile, write_json), 1):
                self.assertEqual(len(batch), 9 if step % 24 == 0 else 64)
                if step <= 24:
                    self.assertTrue(all(r['band'] <= 1 for r in batch))
                seen.append(list(map(pair, batch)))
                write_json(root / 'rollouts' / f'{step:03}.json',
                           dict(questions=[evidence(r, step % 9) for r in batch]))
            self.assertEqual(len(seen), 96)
            self.assertEqual(Counter(p for batch in seen for p in batch), Counter(map(pair, rows)))
            for i in range(0, 96, 24):
                counts = Counter(b for batch in seen[i:i+24] for _, b in batch)
                self.assertEqual(sorted(counts.values()), [370, 370, 370, 371])
            recovered = batches(plan, root, 30, self.fail, write_json)
            self.assertEqual([list(map(pair, batch)) for batch in recovered], seen[30:])

    def test_pass_files_survive_rolling_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'latest.pt'
            for step in range(24, 97, 24):
                path.write_text(str(step))
                preserve(path, step)
            for step in range(24, 97, 24):
                self.assertEqual((path.parent/'checkpoints'/f'update-{step:03}.pt').read_text(), str(step))
