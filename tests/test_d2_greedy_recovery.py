"""Greedy recovery must require complete outputs without launching sampling."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from SFT.distillation.off_policy_kd import run, evaluate
from SFT.distillation.off_policy_kd.config import D2Config, BASELINE_EVAL


class GreedyRecoveryTests(unittest.TestCase):
    def test_cache_requires_last_greedy_shard_but_not_sampled_files(self):
        # A 257-row panel catches an easy recovery bug: the full first shard
        # does not establish completion when the final one-row shard is absent.
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); panel=root/'example';panel.mkdir()
            (panel/'vllm-parity.json').write_text('{}')
            (panel/'fixtures.json').write_text(json.dumps([dict(kind='sql')]*257))
            (panel/'generations-0.json').write_text(json.dumps([{}]*256))
            with patch.object(run,'Path',lambda _:root), patch.object(run.train,'volume',Mock()):
                self.assertFalse(run.cached_generation.local('example',False))
                (panel/'generations-256.json').write_text('[{}]')
                self.assertTrue(run.cached_generation.local('example',False))
                self.assertFalse(run.cached_generation.local('example',True))

    def test_greedy_orchestrator_never_generates_or_scores_sampled_candidates(self):
        identity=dict(resolved_settings=D2Config().identity(),initializer_run='initial')
        inference=SimpleNamespace(generate=SimpleNamespace(remote=Mock()))
        judgment=SimpleNamespace(judge=SimpleNamespace(remote=Mock()))
        sampled=SimpleNamespace(flatten_candidates=SimpleNamespace(remote=Mock()))
        report=SimpleNamespace(report=SimpleNamespace(remote=Mock(return_value='report')))
        exporter=SimpleNamespace(prepare=SimpleNamespace(remote=Mock()))
        cache=SimpleNamespace(remote=Mock(return_value=False))
        with patch.multiple(run,inference=inference,judgment=judgment,pass4=sampled,
                            evaluate=report,export=exporter,cached_generation=cache):
            self.assertEqual(run.evaluate_stage('test',identity,2_000_000,False),'report')
        self.assertEqual(inference.generate.remote.call_count,2)
        self.assertTrue(all(call.args[1] is False for call in inference.generate.remote.call_args_list))
        sampled.flatten_candidates.remote.assert_not_called()
        self.assertEqual(judgment.judge.remote.call_count,2)

    def test_greedy_report_does_not_require_samples_or_overwrite_full_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); source=root/'evaluations'/'current';source.mkdir(parents=True)
            baseline=source.parent/BASELINE_EVAL;baseline.mkdir()
            row=dict(id='a',kind='sql',budget='zero',correct=False,
                     format_adherent=False,length_adherent=False,
                     thinking_tokens=0,abstention_detected=False)
            for folder in (source,baseline):(folder/'scored.json').write_text(json.dumps([row]))
            reports=root/'reports'/'label';reports.mkdir(parents=True)
            (reports/'manifest.json').write_text(json.dumps(dict(resolved_settings=dict(initializer='initial.pt'))))
            full=reports/'results'/'current';full.mkdir(parents=True)
            (full/'results.json').write_text('{"previous_full_report": true}')
            paths={'/vol/sft/evaluations':source.parent,
                   '/vol/sft/distillation/off_policy_kd':root/'reports'}
            with patch.object(evaluate,'Path',lambda value:paths[value]), patch.object(evaluate,'volume',Mock()):
                saved=Path(evaluate.report.local('label','current',False))
            result=json.loads((saved/'results.json').read_text())
            self.assertEqual(saved.name,'current-greedy')
            self.assertFalse(result['pass4_evaluated'])
            self.assertIsNone(result['pass4_sampling'])
            self.assertNotIn('pass_at_4',result['metrics']['sql/zero'])
            self.assertEqual(json.loads((full/'results.json').read_text()),dict(previous_full_report=True))
