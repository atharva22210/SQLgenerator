import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from RL.external_source_profile.business_pool.publish import CEILINGS, verify_prompts
from RL.external_source_profile.final_business.export import pack_prompts


class BusinessSamplePoolTests(unittest.TestCase):
    def test_packed_offsets_cover_the_exact_tokens_for_each_budget(self):
        rows = [
            {'example_id': example_id, 'prompt_variants': {
                budget: {'prompt_ids': [4, ceiling, 12][:length],
                         'reasoning_token_ceiling': ceiling}
                for budget, ceiling in CEILINGS.items()
            }}
            for example_id, length in [('gretel:1', 3), ('shop-sql:1', 2)]
        ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pack_prompts(root, 'train', rows)
            for budget in CEILINGS:
                layout = verify_prompts(root, 'train', rows, budget)
                self.assertEqual(layout['entries'], 2)
                self.assertEqual(layout['tokens'], 5)

            path = root/'train.high.prompt_index.jsonl'
            first, second = [json.loads(line) for line in path.read_text().splitlines()]
            second['offset'] = 4
            path.write_text(json.dumps(first)+'\n'+json.dumps(second)+'\n')
            with self.assertRaisesRegex(ValueError, 'shop-sql:1/high'):
                verify_prompts(root, 'train', rows, 'high')
