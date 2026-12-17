from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from SFT.sql_finetuning.initial_sft.generate import generate_completion
from SFT.sql_finetuning.initial_sft.evaluate import score_completion, score_predictions


class WordTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return text.split()


class TestSQLFinetuningEvaluation(unittest.TestCase):
    def score(self, text, budget='low', reason='eos'):
        return score_completion(text, budget, 'sql', reason, WordTokenizer())

    def test_ceiling_is_independent_of_response_format(self):
        for length in (400, 401):
            with self.subTest(length=length):
                thought = ' '.join(['step'] * length)
                result = self.score(f'<budget>low</budget><think>{thought}</think><sql>SELECT 1</sql>')
                self.assertEqual(result['thinking_tokens'], length)
                self.assertTrue(result['format_adherent'])
                self.assertEqual(result['length_adherent'], length == 400)

    def test_zero_and_truncation(self):
        text = '<budget>zero</budget><sql>SELECT 1</sql>'
        self.assertTrue(self.score(text, 'zero')['length_adherent'])
        self.assertFalse(self.score(text, 'zero', 'token_limit')['length_adherent'])
        self.assertFalse(self.score(text + '<think></think>', 'zero')['length_adherent'])
        self.assertIsNone(self.score('<budget>low</budget><think>unfinished')['thinking_tokens'])

    def test_bare_sql_can_be_scored_without_format_credit(self):
        result = self.score('SELECT 1', 'zero')
        self.assertEqual(result['generated_sql'], 'SELECT 1')
        self.assertFalse(result['format_adherent'])

    @patch('pretraining_experiments.mysql_sft_pilot.judge.judge_rows')
    def test_mysql_adapter_only_sends_eligible_sql(self, judge):
        fixtures = [
            dict(index=1, kind='sql', budget='zero'),
            dict(index=2, kind='sql', budget='zero', mysql_eligible=False),
            dict(index=3, kind='abstention', budget='zero'),
        ]
        predictions = [dict(index=i, completion='<budget>zero</budget><sql>SELECT 1</sql>',
                            stop_reason='eos') for i in (1, 2, 3)]
        judge.side_effect = lambda fixtures, rows: [dict(rows[0], correct=True, runnable=True)]
        results = score_predictions(fixtures, predictions, WordTokenizer(), mysql=True)
        self.assertEqual([row['index'] for row in judge.call_args.args[1]], [1])
        self.assertTrue(results[0]['joint_sql_success'])
        self.assertNotIn('correct', results[1])
        self.assertNotIn('correct', results[2])

    @patch('SFT.sql_finetuning.initial_sft.generate.prompt_ids', return_value=[2])
    def test_generation_preserves_text_after_sql_until_eos(self, prompt):
        tokens = iter([3, 4, 0])

        def generate(context, max_new_tokens):
            return torch.cat((context, torch.tensor([[next(tokens)]])), dim=1)

        model = SimpleNamespace(config=SimpleNamespace(max_seq_len=8), generate=generate)
        pieces = {3: '</sql>', 4: ' trailing text'}
        tokenizer = SimpleNamespace(
            eos_token_id=0,
            decode=lambda ids, **kwargs: ''.join(pieces[token] for token in ids),
        )
        row = dict(index=1, budget='zero', schema='schema', question='question')
        result = generate_completion(model, tokenizer, row, 'cpu', 4)
        self.assertEqual(result['completion'], '</sql> trailing text')
        self.assertEqual(result['stop_reason'], 'eos')
