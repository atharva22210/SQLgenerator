"""Check split and target boundaries that could invalidate the pilot."""
import unittest

from pretraining_experiments.mysql_sft_pilot.panel import schema
from pretraining_experiments.mysql_sft_pilot.run import batch


class ToyTokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


class PilotTests(unittest.TestCase):
    def test_schema_ignores_fixture_values(self):
        ddl = "CREATE TABLE t (x INT); "
        self.assertEqual(schema(ddl + "INSERT INTO t VALUES (1)"),
                         schema(ddl + "INSERT INTO t VALUES (2)"))

    def test_first_answer_and_eos_supervised_padding_ignored(self):
        inputs, targets = batch([dict(prompt="AB", reference="X"),
                                 dict(prompt="A", reference="Y")], ToyTokenizer(), "cpu")
        self.assertEqual(inputs.shape, targets.shape)
        self.assertEqual(targets[0, :3].tolist(), [-100, -100, ord("X")])
        self.assertEqual(targets[1, -2:].tolist(), [0, -100])
