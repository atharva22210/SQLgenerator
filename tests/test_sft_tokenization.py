"""Exact SFT text, assistant masks, inference prefixes and checkpoint resume."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from pretraining_experiments.sft_data_analysis import tokenize as prep
from pretraining_experiments.sft_data_analysis.messages import chat_messages, format_messages, sql_messages
from training.sft_dataset import collate_examples, iter_examples


def tiny_tokenizer():
    """Train a local byte-level BPE fixture, with no downloads or cached assets."""
    backend = Tokenizer(models.BPE(unk_token='<unk>'))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                 special_tokens=['<|endoftext|>', '<|pad|>', '<unk>'])
    backend.train_from_iterator(['User:\nThinking budget: zero\n\nAssistant:\n<budget>zero</budget>\n',
                                 'Schema: orders(id INT) Question: count orders SELECT COUNT(*) FROM orders',
                                 '<think>Check schema.</think>\n<sql>SELECT 1</sql> café 🐧'], trainer)
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token='<|endoftext|>', pad_token='<|pad|>')


class SFTTokenizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = tiny_tokenizer()

    def test_every_sql_budget_roundtrips_and_inference_prefix_matches_training(self):
        for budget in ('zero', 'low', 'medium', 'high'):
            with self.subTest(budget=budget):
                row = dict(budget=budget, schema='CREATE TABLE orders (name TEXT)',
                           question='Find café 🐧', reasoning='' if budget == 'zero' else 'Check the supplied schema.',
                           sql="SELECT name FROM orders WHERE name = 'café 🐧';")
                messages = sql_messages(row)
                encoded = prep.encode_conversations(self.tokenizer, [messages])[0]
                prep.validate_encoded(encoded, self.tokenizer.eos_token_id)
                decoded = self.tokenizer.decode(encoded['input_ids'], clean_up_tokenization_spaces=False)
                self.assertEqual(decoded, prep.rendered_text(messages, self.tokenizer.eos_token))
                span = encoded['assistant_spans'][0]
                self.assertEqual(prep.prompt_ids(self.tokenizer, messages[:1]), encoded['input_ids'][:span['start']])
                self.assertEqual(encoded['labels'][:span['start']], [prep.IGNORE] * span['start'])
                target = self.tokenizer.decode(encoded['labels'][span['start']:span['stop']], clean_up_tokenization_spaces=False)
                self.assertEqual(target, messages[1]['content'] + self.tokenizer.eos_token)
                self.assertEqual('<think>' in decoded, budget != 'zero')

    def test_abstention_thought_and_clarification_are_supervised_without_sql(self):
        for budget in ('zero', 'low', 'medium'):
            messages = format_messages(budget=budget, schema='CREATE TABLE employees (id INT)',
                                       question='Count orders', reasoning='' if budget == 'zero' else 'Orders is not defined.',
                                       answer='Please provide the orders schema.')
            row = prep.encode_conversations(self.tokenizer, [messages])[0]
            text = self.tokenizer.decode([v for v in row['labels'] if v != prep.IGNORE], clean_up_tokenization_spaces=False)
            self.assertNotIn('<sql>', text)
            self.assertIn('Please provide the orders schema.', text)
            if budget != 'zero':
                self.assertIn('<think>\nOrders is not defined.\n</think>', text)

    def test_multiturn_chat_masks_every_user_and_teaches_each_assistant_eos(self):
        messages = chat_messages([dict(role='user', content='Hi'), dict(role='assistant', content='Hello'),
                                  dict(role='user', content='Thanks'), dict(role='assistant', content='You are welcome')])
        row = prep.encode_conversations(self.tokenizer, [messages])[0]
        prep.validate_encoded(row, self.tokenizer.eos_token_id)
        self.assertEqual(len(row['assistant_spans']), 2)
        self.assertEqual(row['input_ids'].count(self.tokenizer.eos_token_id), 2)
        self.assertEqual(sum(v != prep.IGNORE for v in row['labels']), row['supervised_tokens'])
        for span, message in zip(row['assistant_spans'], messages[1::2]):
            text = self.tokenizer.decode(row['labels'][span['start']:span['stop']], clean_up_tokenization_spaces=False)
            self.assertEqual(text, message['content'] + self.tokenizer.eos_token)
        final_span = row['assistant_spans'][-1]
        self.assertEqual(prep.prompt_ids(self.tokenizer, messages[:-1]), row['input_ids'][:final_span['start']])

    def test_independent_audit_rejects_supervised_user_or_missing_eos(self):
        row = prep.encode_conversations(self.tokenizer, [[dict(role='user', content='Hello'), dict(role='assistant', content='Hi')]])[0]
        bad = deepcopy(row)
        bad['labels'][0] = bad['input_ids'][0]
        with self.assertRaises(ValueError):
            prep.validate_encoded(bad, self.tokenizer.eos_token_id)
        bad = deepcopy(row)
        bad['input_ids'][-1] = self.tokenizer.pad_token_id
        with self.assertRaises(ValueError):
            prep.validate_encoded(bad, self.tokenizer.eos_token_id)

    def fixture(self, root):
        normal, abstention = dict(workspace='ansh251', tokenizer_sha256=prep.TOKENIZER_SHA256, files={}), dict(workspace='ansh251', tokenizer_sha256=prep.TOKENIZER_SHA256, files={})
        for split in ('train', 'val'):
            for budget in ('zero', 'low', 'medium', 'high'):
                key = f'sql_optional_zero/{split}.parquet' if budget == 'zero' else f'sql/{split}/{budget}.parquet'
                path = root / 'splits-domain-v2' / key
                path.parent.mkdir(parents=True, exist_ok=True)
                row = dict(source_id=1 if split == 'train' else 2, schema_group='family-' + split,
                           budget=budget, schema='CREATE TABLE orders (id INT)', question='Count orders',
                           reasoning='' if budget == 'zero' else 'Use the defined orders table.', sql='SELECT COUNT(*) FROM orders')
                pq.write_table(pa.Table.from_pylist([row]), path)
                normal['files'][key] = dict(path=str(path.relative_to(root)), rows=1, bytes=path.stat().st_size, sha256=prep.digest(path))
            for budget in ('zero', 'low', 'medium'):
                path = root / 'abstention-v1' / split / (budget + '.parquet')
                path.parent.mkdir(parents=True, exist_ok=True)
                row = dict(source_id=3 if split == 'train' else 4, source_schema_group='missing-' + split,
                           budget=budget, schema='CREATE TABLE employees (id INT)', question='Count orders',
                           reasoning='' if budget == 'zero' else 'Orders is not defined.',
                           clarification='Please supply the orders schema.', answerable=False)
                row['messages'] = format_messages(budget=budget, schema=row['schema'], question=row['question'],
                                                  reasoning=row['reasoning'], answer=row['clarification'])
                pq.write_table(pa.Table.from_pylist([row]), path)
                abstention['files'][f'{split}/{budget}.parquet'] = dict(rows=1, bytes=path.stat().st_size, sha256=prep.digest(path))
        for split in ('train', 'val', 'test'):
            path = root / 'splits-v1/smoltalk' / (split + '.parquet')
            path.parent.mkdir(parents=True, exist_ok=True)
            base = dict(source_split=split, group_id='chat-' + split)
            valid = [dict(role='user', content='Hi'), dict(role='assistant', content='Hello')]
            rows = [dict(base, source_row=0, messages=valid),
                    dict(base, source_row=1, messages=[dict(role='system', content='Needed context')] + valid),
                    dict(base, source_row=2, messages=valid + [dict(role='user', content='No answer')]),
                    dict(base, source_row=3, messages=[dict(role='user', content='x ' * 5000), valid[1]])]
            pq.write_table(pa.Table.from_pylist(rows), path)
            normal['files'][f'smoltalk/{split}.parquet'] = dict(path=str(path.relative_to(root)), rows=4, bytes=path.stat().st_size, sha256=prep.digest(path))
        (root / 'splits-domain-v2/manifest.json').write_text(json.dumps(normal))
        (root / 'abstention-v1/manifest.json').write_text(json.dumps(abstention))

    def test_complete_build_covers_all_buckets_excludes_whole_chats_and_resumes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            count = 0
            def interrupt():
                nonlocal count
                count += 1
                if count == 3:
                    raise RuntimeError('Simulated interruption after committed shard')
            with patch.object(prep, 'load_tokenizer', return_value=self.tokenizer):
                with self.assertRaisesRegex(RuntimeError, 'Simulated'):
                    prep.build_tokenized_dataset(root, checkpoint=interrupt)
                self.assertFalse((root / 'tokenized/manifest.json').exists())
                report = prep.build_tokenized_dataset(root)
                with patch.object(prep, 'encode_conversations', side_effect=AssertionError('Completed shard was re-encoded')):
                    again = prep.build_tokenized_dataset(root)
            self.assertEqual(report, again)
            self.assertTrue(report['ready'])
            self.assertFalse(report['labels_shifted'])
            self.assertEqual(len(report['buckets']), 17)
            for split in ('train','val','test'):
                bucket = report['buckets']['chat/' + split]
                self.assertEqual(bucket['source_rows'], 4)
                self.assertEqual(bucket['rows'], 1)
                self.assertEqual(bucket['excluded'], dict(system_message=1, invalid_role_order=1, over_context=1))
            examples = list(iter_examples(root / 'tokenized', 'sql/train/low'))
            self.assertEqual(len(examples), 1)
            shard = root / 'tokenized' / report['buckets']['sql/train/low']['files'][0]
            with shard.open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                list(iter_examples(root / 'tokenized', 'sql/train/low'))

    def test_collator_labels_match_existing_model_shift_and_padding_is_ignored(self):
        import torch
        import torch.nn.functional as F
        from model.transformer_35m import Transformer, TransformerConfig
        messages = [[dict(role='user', content='Hi'), dict(role='assistant', content='Hello')],
                    [dict(role='user', content='Longer question'), dict(role='assistant', content='Longer answer')]]
        rows = prep.encode_conversations(self.tokenizer, messages)
        batch = collate_examples(rows, self.tokenizer.pad_token_id)
        self.assertTrue(torch.all(batch['labels'][0, len(rows[0]['input_ids']):] == prep.IGNORE))
        config = TransformerConfig(vocab_size=len(self.tokenizer), max_seq_len=batch['input_ids'].shape[1],
                                   n_layers=1, d_model=32, n_heads=4, n_kv_heads=2, ffn_dim=64)
        model = Transformer(config)
        logits, loss = model(**batch)
        expected = F.cross_entropy(logits[:, :-1].reshape(-1, len(self.tokenizer)), batch['labels'][:, 1:].reshape(-1), ignore_index=prep.IGNORE)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
