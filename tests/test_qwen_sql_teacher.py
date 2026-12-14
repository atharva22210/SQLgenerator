"""Policy boundaries, result comparison, durable resume, and exact SFT targets."""
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from pretraining_experiments.qwen_sql_teacher import core, pipeline as p
from pretraining_experiments.qwen_sql_teacher.execution import cell_key,compare_values,query_ordered
from pretraining_experiments.qwen_sql_teacher.export import inference_messages,verify_export
from pretraining_experiments.sft_data_analysis.tokenize import validate_encoded


class CharacterTokenizer:
    """Deterministic local fixture, including the real encoder's exact EOS rule."""
    eos_token_id = 1000000
    eos_token = '<EOS>'

    def encode(self,text,**kwargs):
        return [ord(c) for c in text]

    def __call__(self,texts,**kwargs):
        return {'input_ids':[self.encode(t) for t in texts]}

    def decode(self,ids,**kwargs):
        return ''.join(self.eos_token if v==self.eos_token_id else chr(v) for v in ids)

    def batch_decode(self,rows,**kwargs):
        return [self.decode(row) for row in rows]


def row(split='train',group='low',source='1'):
    return dict(example_id=f'sql:{split}:{group}:{source}',source_id=source,schema_group='family-'+source,
                split=split,budget=group,question='Return one',schema='CREATE TABLE t (id INT);',
                sql='SELECT 1',domain=split+'_domain',sql_complexity='basic SQL',
                sql_context='CREATE TABLE t (id INT); INSERT INTO t VALUES (1);')


def generated(query='SELECT 2',reason='Check the request.'):
    return dict(text='\n<think>\n'+reason+'\n</think>\n<sql>\n'+query+'\n</sql>\n',
                finish_reason='stop',prompt_tokens=50,output_tokens=30)


def bundle(root):
    files,rows = {},[]
    for split in ('train','val'):
        for group in core.GROUPS:
            r=row(split,group,split+'-'+group);rows.append(r)
            relative=f'splits-domain-v2/sql/{split}/{group}.parquet'
            path=root/relative;path.parent.mkdir(parents=True,exist_ok=True)
            pq.write_table(pa.Table.from_pylist([r]),path)
            files[f'sql/{split}/{group}.parquet']=dict(path=relative,bytes=path.stat().st_size,sha256=p.digest(path))
    candidates=root/'prepared/mysql-candidates.parquet';candidates.parent.mkdir()
    pq.write_table(pa.Table.from_pylist([dict(id=r['source_id'],sql_context=r['sql_context']) for r in rows]),candidates)
    p.atomic_json(root/'source-manifest.json',dict(files={'prepared/mysql-candidates.parquet':
        dict(bytes=candidates.stat().st_size,sha256=p.digest(candidates))}))
    p.atomic_json(root/'splits-domain-v2/manifest.json',dict(workspace='ansh251',tokenizer_sha256=p.TOKENIZER_SHA256,files=files))


class TeacherTests(unittest.TestCase):
    def test_prompt_has_only_schema_question_and_no_old_limits_or_answers(self):
        r=row();r.update(sql='SECRET OLD SQL',reasoning='SECRET TRACE',sql_explanation='SECRET EXPLANATION')
        prompt=core.teacher_messages(r)
        self.assertEqual([m['role'] for m in prompt],['system','user'])
        self.assertIn(r['schema'],prompt[1]['content']);self.assertIn(r['question'],prompt[1]['content'])
        text='\n'.join(m['content'] for m in prompt)
        for forbidden in ('SECRET','INSERT INTO','400','450','1024','Thinking budget:'):
            self.assertNotIn(forbidden,text)

    def test_teacher_styles_vary_but_student_has_no_system_turn(self):
        systems=[core.teacher_messages(row(group=g))[0]['content'] for g in core.GROUPS]
        self.assertEqual(len(set(systems)),3)
        for text,phrase in zip(systems,['1-2','3-5','6-10']):
            self.assertIn(phrase,text)
        for group in core.GROUPS:
            _,messages=core.select_response(row(group=group),generated(),dict(status='compared',equal=True))
            self.assertEqual([m['role'] for m in messages],['user','assistant'])
            self.assertNotIn('reasoning style',messages[0]['content'])

    def test_exact_original_group_policy(self):
        for split in ('train','val'):
            for group in core.GROUPS:
                required=split=='val'
                decision,messages=core.select_response(row(split,group),generated(),dict(status='compared',equal=False))
                self.assertEqual(decision['retained'],not required)
                if messages:
                    self.assertEqual(messages[1]['content'],generated()['text'])
                decision,messages=core.select_response(row(split,group),generated(),dict(status='compared',equal=True))
                self.assertTrue(decision['retained'])
                self.assertEqual(messages[1]['content'],generated()['text'])

    def test_required_comparison_never_falls_back_to_ast_or_missing_result(self):
        for result in (None,dict(status='teacher_execution_error',equal=False)):
            d,m=core.select_response(row('val'),generated('SELECT 1'),result)
            self.assertFalse(d['retained']);self.assertIsNone(m)
        # Even textually different queries may be accepted after real equality.
        d,_=core.select_response(row('val'),generated('SELECT COUNT(*) FROM t'),dict(status='compared',equal=True))
        self.assertTrue(d['retained'])

    def test_new_generation_never_uses_old_reasoning_ceilings_or_old_answer_gate(self):
        for group in core.GROUPS:
            r=row('train',group);r['sql']='invalid old target'
            value=generated(reason='R'*700)
            decision,messages=core.select_response(r,value)
            self.assertTrue(decision['retained'])
            self.assertEqual(messages[1]['content'],value['text'])

    def test_unfinished_and_unsafe_or_malformed_targets_quarantined(self):
        value=generated();value['finish_reason']='length'
        self.assertFalse(core.select_response(row(),value)[0]['retained'])
        for sql in ('DELETE FROM t','SELECT 1; DROP TABLE t','SELECT SLEEP(9)',"SELECT 1 INTO OUTFILE '/tmp/x'"):
            with self.subTest(sql=sql):
                self.assertFalse(core.select_response(row(),generated(sql))[0]['retained'])
        self.assertFalse(core.select_response(row(),dict(text='```sql\nSELECT 1\n```',finish_reason='stop'))[0]['retained'])

    def test_result_equality_preserves_duplicates_columns_order_null_and_literals(self):
        check=lambda a,b,ordered=False,ac=1,bc=1:compare_values(a,b,ordered=ordered,left_columns=ac,right_columns=bc)
        self.assertTrue(check([(1,),(2,)],[(2,),(Decimal('1.00'),)]))
        self.assertFalse(check([(1,),(1,)],[(1,)]))
        self.assertFalse(check([(1,),(2,)],[(2,),(1,)],ordered=True))
        self.assertFalse(check([],[],ac=1,bc=2))
        self.assertTrue(check([],[]))
        self.assertFalse(check([(None,)],[(0,)]))
        self.assertFalse(check([('A',)],[('a',)]))
        self.assertFalse(check([(0.1+0.2,)],[(Decimal('.3'),)]))
        self.assertEqual(cell_key(Decimal('123456789012345678901234567890.000')),('number','123456789012345678901234567890'))
        self.assertTrue(query_ordered('SELECT id FROM t ORDER BY id'))
        self.assertFalse(query_ordered('SELECT * FROM (SELECT id FROM t ORDER BY id) q'))

    def test_generation_resume_rejects_tampering_and_changed_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);bundle(root)
            job=p.prepare_job(root,'test',core.Config(batch_size=2))
            calls=[]
            def model(rows):
                calls.append(len(rows))
                if len(calls)==2:raise RuntimeError('simulated interrupted batch')
                return [generated() for r in rows]
            with self.assertRaises(RuntimeError):p.generate(job,model)
            calls.clear()
            p.generate(job,lambda rows:calls.append(len(rows)) or [generated() for r in rows])
            self.assertEqual(sum(calls),4)
            with self.assertRaisesRegex(ValueError,'changed'):
                p.prepare_job(root,'test',core.Config(batch_size=3))
            raw=job/'raw/000000.json';doc=json.loads(raw.read_text());doc['outputs'][0]['text']='altered'
            p.atomic_json(raw,doc)
            with self.assertRaisesRegex(ValueError,'checkpoint'):list(p.journal_batches(job))

    def test_rebatch_reuses_verified_answers_and_counts_only_fresh_tokens_in_speed(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);bundle(root)
            old=p.prepare_job(root,'old',core.Config(batch_size=2))
            calls=[]
            def interrupted(rows):
                calls.append(1)
                if len(calls)>1:raise RuntimeError('paused')
                return [generated() for _ in rows]
            with self.assertRaises(RuntimeError):p.generate(old,interrupted)
            new=p.prepare_job(root,'new',core.Config(batch_size=3,max_num_seqs=200))
            imported=p.import_generations(new,old)
            self.assertEqual(imported['reused_rows'],2)
            calls.clear()
            result=p.generate(new,lambda rows:calls.append(len(rows)) or [generated() for _ in rows])
            self.assertEqual(sum(calls),4)
            self.assertEqual(result['reused_generations'],2)
            self.assertEqual(result['new_generations'],4)
            self.assertEqual(result['output_tokens'],180)
            self.assertEqual(result['new_output_tokens'],120)
            bad=p.prepare_job(root,'bad',core.Config(seed=43))
            with self.assertRaisesRegex(ValueError,'seed'):p.import_generations(bad,old)

    def test_full_cpu_flow_waits_for_thresholds_and_preserves_raw_body_in_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);bundle(root)
            job=p.prepare_job(root,'test',core.Config(batch_size=2))
            p.generate(job,lambda rows:[generated() for r in rows])
            calls=[]
            def executor(context,old,new):
                calls.append((old,new))
                return dict(status='compared',equal=True,both_empty=True,both_all_null=False)
            p.compare(job,executor)
            self.assertEqual(len(calls),3)  # only the three validation groups
            p.compare(job,lambda *args:self.fail('Completed pairs must not run again'))
            tok=CharacterTokenizer()
            measured=p.measure(job,tok)
            self.assertFalse(measured['ready']);self.assertIsNone(measured['thresholds'])
            self.assertEqual(measured['retained'],6)
            self.assertFalse((job/'tokenized/manifest.json').exists())
            result=p.finalize(job,tok,100,200,1000)
            self.assertTrue(result['ready'])
            self.assertEqual(sum(x['rows'] for x in result['buckets'].values()),6)
            # All short responses now belong to NEW low, including original
            # high. Only validation required agreement before rebinning.
            self.assertEqual(set(result['buckets']),{'sql/train/low','sql/val/low'})
            for relative in result['files']:
                for r in pq.read_table(job/'tokenized'/relative).to_pylist():
                    validate_encoded(r,tok.eos_token_id)
                    supervised=tok.decode([v for v in r['labels'] if v!=-100])
                    self.assertEqual(supervised,'<budget>low</budget>\n'+generated()['text']+tok.eos_token)
            with self.assertRaisesRegex(ValueError,'thresholds changed'):
                p.finalize(job,tok,101,200,1000)
            path=job/'analysis'/next(iter(measured['files']))
            path.write_bytes(b'corrupted')
            # Finalized data stays checksum-verified and immutable on reuse.
            self.assertTrue(p.finalize(job,tok,100,200,1000)['ready'])

    def test_final_six_bins_threshold_boundaries_and_manifest_bound_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);bundle(root)
            job=p.prepare_job(root,'final',core.Config(batch_size=2))
            lengths={('train','low'):55,('train','medium'):56,('train','high'):80,
                     ('val','low'):8,('val','medium'):79,('val','high'):512}
            p.generate(job,lambda rows:[generated(reason='R'*lengths[r['split'],r['budget']]) for r in rows])
            p.compare(job,lambda *args:dict(status='compared',equal=True))
            tok=CharacterTokenizer();p.measure(job,tok)
            p.finalize(job,tok,55,79,512)
            checked=verify_export(job,tok)
            self.assertTrue(checked['passed']);self.assertEqual(checked['verified_rows'],6)
            self.assertEqual(set(checked['bins'].values()),{1})
            for budget,cap in [('low',55),('medium',79),('high',512)]:
                messages=inference_messages(job/'tokenized',budget=budget,schema='CREATE TABLE t(id INT)',question='Count rows')
                self.assertEqual([m['role'] for m in messages],['user'])
                self.assertIn('at most '+str(cap)+' reasoning tokens',messages[0]['content'])


if __name__=='__main__':
    unittest.main()
