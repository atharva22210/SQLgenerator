"""Token shares must survive unequal lengths, bucket cycling and disk resume."""
import copy
import io
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from training.token_mixture import TokenShareSampler


class TokenMixtureTests(unittest.TestCase):
    def sampler(self, share=.5):
        pools = {key:[dict(example_id=f'{key}{i}', sequence_length=length,
                           supervised_tokens=length//2) for i in range(3)]
                 for key,length in [('short',100),('long',400)]}
        return TokenShareSampler(pools,dict(short=share,long=1-share))

    def test_equal_token_shares_do_not_mean_equal_example_shares(self):
        sampler = self.sampler()
        for _ in range(1000): sampler.next()
        self.assertAlmostEqual(sampler.tokens['short']/sum(sampler.tokens.values()),.5,delta=.003)
        self.assertAlmostEqual(sampler.examples['short']/sum(sampler.examples.values()),.8,delta=.003)
        self.assertAlmostEqual(sum(v for k,v in sampler.metrics().items() if k.endswith('/input_share')),1.)

    def test_disk_resume_reproduces_multiple_epoch_transitions(self):
        import torch
        sampler = self.sampler()
        for _ in range(37): sampler.next()
        buffer = io.BytesIO()
        torch.save(sampler.state_dict(), buffer)
        buffer.seek(0)
        state = torch.load(buffer, weights_only=True)
        expected = [sampler.next()['example_id'] for _ in range(100)]
        resumed = self.sampler()
        resumed.load_state_dict(state)
        self.assertEqual([resumed.next()['example_id'] for _ in range(100)],expected)
        self.assertEqual(sampler.metrics(),resumed.metrics())
        with self.assertRaisesRegex(ValueError,'configuration changed'):
            self.sampler(.6).load_state_dict(state)

    def test_snapshot_does_not_alias_live_state(self):
        sampler = self.sampler()
        snapshot = sampler.state_dict()
        saved = copy.deepcopy(snapshot)
        for _ in range(100): sampler.next()
        self.assertEqual(snapshot,saved)

    def test_schedule_boundaries(self):
        from SFT.sql_finetuning.qwen_sft.train import rate, TOTAL
        self.assertEqual(rate(0,.004),0)
        self.assertAlmostEqual(rate(TOTAL*.03,.004),.004)
        self.assertAlmostEqual(rate(TOTAL,.004),0)
        self.assertAlmostEqual(rate(TOTAL+100,.004),0)

    def test_high_mask_keeps_only_agreement_and_rejects_changed_journal(self):
        from SFT.sql_finetuning.token_share.data import retained_high_ids
        from pretraining_experiments.qwen_sql_teacher.core import fingerprint
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'tokenized').mkdir()
            manifest = root/'tokenized/manifest.json'
            manifest.write_text('{}')
            (root/'audit/rows').mkdir(parents=True)
            rows = [dict(source_id=str(i),comparison=dict(status='compared' if i<12042 else 'teacher_execution_error',
                                                         equal=i<7454)) for i in range(13110)]
            journal = root/'audit/rows/000000.json'
            journal.write_text(json.dumps(dict(records=rows,sha256=fingerprint(rows))))
            summary = root/'audit/summary.json'
            summary.write_text(json.dumps(dict(complete=True,full_bin=True,total=13110,matches=7454,
                identity=dict(source=str(root),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()))))
            selected,_ = retained_high_ids(summary)
            self.assertEqual(selected,{str(i) for i in range(7454)})
            rows[7454]['comparison']['equal'] = True
            journal.write_text(json.dumps(dict(records=rows,sha256='unchanged-old-hash')))
            with self.assertRaisesRegex(ValueError,'checksum differs'):
                retained_high_ids(summary)
