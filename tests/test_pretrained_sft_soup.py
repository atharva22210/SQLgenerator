"""Weight interpolation preserves provenance and discards invalid optimizer state."""
import unittest
import io
import json
from types import SimpleNamespace
import torch

from SFT.sql_finetuning.pretrained_sft_soup.run import blend_checkpoint


class SoupTests(unittest.TestCase):
    def test_twenty_eighty_uses_the_correct_sources_and_preserves_exposure(self):
        pre = dict(model_config=dict(width=2),model={'w':torch.tensor([0.,10.])})
        sft = dict(model_config=dict(width=2),model={'w':torch.tensor([10.,0.])},
                   tokens=8000156,optimizer={'not_valid_after_blending':True})
        blended = blend_checkpoint(pre,sft,'soup',dict(weights=[.2,.8]))
        torch.testing.assert_close(blended['model']['w'],torch.tensor([8.,2.]))
        self.assertEqual(blended['tokens'],8000156)
        self.assertNotIn('optimizer',blended)
        self.assertTrue(blended['inference_only'])
        torch.testing.assert_close(pre['model']['w'],torch.tensor([0.,10.]))

    def test_architecture_mismatch_and_nonfinite_values_are_rejected(self):
        pre = dict(model_config=dict(width=2),model={'w':torch.tensor([0.,1.])})
        bad = dict(model_config=dict(width=3),model={'w':torch.tensor([0.,1.])},tokens=8)
        with self.assertRaises(ValueError):
            blend_checkpoint(pre,bad,'soup',{})
        bad['model_config'] = pre['model_config']
        bad['model']['w'][0] = float('nan')
        with self.assertRaisesRegex(ValueError,'finite'):
            blend_checkpoint(pre,bad,'soup',{})

    def test_model_weight_charts_use_a_fraction_axis(self):
        from SFT.sql_finetuning.tracking import verify
        key = 'eval/sql/high/greedy_accuracy'
        points = [[.8,.45],[1.,.46]]
        table = json.dumps(dict(columns=['sft_weight',key],data=points))
        remote_file = SimpleNamespace(name='media/table/charts/'+key.replace('/','_')+'_table_0.table.json',
            download=lambda **kwargs:io.StringIO(table))
        remote = SimpleNamespace(scan_history=lambda **kwargs:iter([
            {'sft_weight':.8000000119,key:.45},{'sft_weight':1.,key:.46}]),files=lambda:[remote_file])
        verify(remote,{key:points},step_metric='sft_weight')
