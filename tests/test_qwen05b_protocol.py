"""Native prompt boundaries and wrapper normalization cannot repair answers."""
import unittest
from RL.qwen05b_baseline.protocol import recover_user,normalize_wrapper


class ProtocolTests(unittest.TestCase):
    def test_user_text_preserved_exactly(self):
        user='Thinking budget: zero (no thinking block).\n\nSchema:\nCREATE TABLE t(x INT);\n\nQuestion:\nCount rows.'
        self.assertEqual(recover_user('User:\n'+user+'\n\nAssistant:\n'),user)

    def test_bad_role_boundaries_fail(self):
        with self.assertRaises(ValueError):recover_user('Question: hello')

    def test_one_complete_fence_only(self):
        self.assertEqual(normalize_wrapper('```sql\nSELECT "a  b" FROM t;\n```'),'SELECT "a  b" FROM t;')
        self.assertEqual(normalize_wrapper('```mysql\nSELECT 1\n```'),'SELECT 1')

    def test_prose_multiple_blocks_and_incomplete_fences_unchanged(self):
        for text in ['Here is SQL:\n```sql\nSELECT 1\n```','```sql\nSELECT 1','```sql\nSELECT 1\n```\n```sql\nSELECT 2\n```']:
            self.assertEqual(normalize_wrapper(text),text)

    def test_bare_or_tagged_sql_is_not_rewritten(self):
        for text in ['  SELECT 1;\n','<sql>SELECT 1</sql>','not SQL at all']:
            self.assertEqual(normalize_wrapper(text),text)
