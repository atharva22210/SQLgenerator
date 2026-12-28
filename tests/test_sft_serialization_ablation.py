"""Serialization may alter presentation, never SQL schema facts or answers."""
import unittest
from RL.prompt_serialization_ablation.shared import canonical_creates,render_pair


class SerializationTests(unittest.TestCase):
    def test_pipeline_preserves_qualified_schema_and_reference(self):
        class Tokenizer:
            def encode(self,text,add_special_tokens=False):return list(text.encode())
        row=dict(mysql_schema='-- database x\nCREATE TABLE `x`.`t` (`id` INT PRIMARY KEY, s VARCHAR(12));',
                 question='Which IDs exist?',reference_sql='SELECT id FROM x.t')
        result=render_pair(row,Tokenizer())
        self.assertEqual(canonical_creates(row['mysql_schema']),canonical_creates(result['sft_schema']))
        self.assertIn('`x`.`t`',result['sft_schema'])
        self.assertNotIn('SELECT id FROM x.t',bytes(result['sft_prompt_ids']).decode())
        self.assertEqual(row['reference_sql'],'SELECT id FROM x.t')


if __name__=='__main__':unittest.main()
