"""D2 boundary tests: causal predictions, EOS, chunking, pure KD and exact resume."""
import copy
import json
from pathlib import Path
import random
import tempfile
import unittest
import torch
from torch import nn
from tokenizers import Tokenizer,models,trainers,pre_tokenizers,decoders
from transformers import PreTrainedTokenizerFast
from model.transformer_35m import Transformer,TransformerConfig
from pretraining_experiments.sft_data_analysis.tokenize import encode_conversations
from SFT.distillation.off_policy_kd.config import D2Config,learning_rate
from SFT.distillation.off_policy_kd.data import pair_example,completion_offsets
from SFT.distillation.off_policy_kd.alignment import align_offsets,AlignedGOLD
from SFT.distillation.off_policy_kd.loss import chunked_gold
from SFT.distillation.off_policy_kd.checkpoint import save_checkpoint,restore,trim_history
from SFT.catastrophic_forgetting_mitigation.sampling import ReplaySampler


def tokenizer(size,eos):
    raw=Tokenizer(models.BPE());raw.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder=decoders.ByteLevel()
    raw.train_from_iterator(['SELECT customer_id FROM users; café 用户','<budget>low</budget>\n<think>Check columns.</think>\n<sql>SELECT customer_id FROM users;</sql>']*3,
        trainers.BpeTrainer(vocab_size=size,special_tokens=[eos],initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok=PreTrainedTokenizerFast(tokenizer_object=raw,eos_token=eos)
    tok.chat_template="{% for m in messages %}{{ m['role'] + ': ' + m['content'] + '\\n' }}{% endfor %}assistant: "
    return tok


class D2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.st=tokenizer(280,'<eos>');cls.tt=tokenizer(320,'<end>')

    def row(self,kind='sql',budget='low'):
        text='<budget>'+budget+'</budget>\n'+('<think>Check columns.</think>\n' if budget!='zero' else '')
        text+= '<sql>SELECT customer_id FROM users;</sql>' if kind=='sql' else 'I cannot answer without the missing table.'
        encoded=encode_conversations(self.st,[[dict(role='user',content='Thinking budget: '+budget+'\n\nSchema: users(customer_id). Question: list users.'),dict(role='assistant',content=text)]])[0]
        return dict(encoded,example_id=kind+budget,source_id=kind+budget,kind=kind,budget=budget,split='train')

    def pair(self,**kw):return pair_example(self.row(**kw),self.st,self.tt)

    def test_full_unicode_bytes_and_split_group_eos(self):
        _,offsets=completion_offsets(self.st,'café 用户')
        self.assertEqual(offsets[-1][1],len('café 用户'.encode()))
        a,b=align_offsets([(0,2),(2,4),(4,4)],[(0,4),(4,4)])
        self.assertEqual(a,[[0,1],[2]]);self.assertEqual(b,[[0],[1]])
        with self.assertRaises(ValueError):align_offsets([(0,2),(2,2)],[(0,4),(4,4)])
        with self.assertRaises(ValueError):align_offsets([(0,1),(2,3),(3,3)],[(0,3),(3,3)])

    def test_pair_masks_completion_and_separate_native_prompts(self):
        p=self.pair();self.assertEqual(p.student_ids[p.student_start:],p.student_targets)
        self.assertEqual(p.teacher_ids[p.teacher_start:],p.teacher_targets)
        self.assertEqual(p.student_offsets[-1],p.teacher_offsets[-1])
        self.assertEqual(p.teacher_targets[-1],self.tt.eos_token_id)
        self.assertNotIn('<sql>SELECT customer_id',self.tt.decode(p.teacher_ids[:p.teacher_start]))
        for kind,budget in [('sql','zero'),('abstention','zero'),('abstention','low')]:
            p=self.pair(kind=kind,budget=budget);self.assertGreater(p.target_count,0)
        row=self.row();row['split']='val'
        with self.assertRaises(ValueError):pair_example(row,self.st,self.tt)
        with self.assertRaises(ValueError):pair_example(self.row(),self.st,self.tt,teacher_context=3)
        row=self.row();row['labels'][0]=row['input_ids'][0]
        with self.assertRaises(ValueError):pair_example(row,self.st,self.tt)

    def kernels(self,config=None):return AlignedGOLD(self.st,self.tt,config or D2Config())

    def calculation(self,chunk):
        torch.manual_seed(7);p=self.pair();k=self.kernels()
        sh=torch.randn(len(p.student_ids),6,requires_grad=True)
        th=torch.randn(len(p.teacher_ids),7,requires_grad=True)
        sm=nn.Linear(6,len(self.st),bias=False);tm=nn.Linear(7,len(self.tt),bias=False);tm.requires_grad_(False)
        loss,metrics=chunked_gold(sh,th,sm,tm,p,k,chunk);loss.backward()
        return loss.detach(),sh.grad,sm.weight.grad,th.grad,tm.weight.grad,metrics

    def test_chunk_invariant_gradients_teacher_frozen_prompt_mask(self):
        a=self.calculation(1);b=self.calculation(10000)
        for i in (0,1,2):torch.testing.assert_close(a[i],b[i],atol=2e-6,rtol=2e-5)
        self.assertAlmostEqual(a[5]['teacher_matched_mass'],b[5]['teacher_matched_mass'],places=6)
        self.assertIsNone(a[3]);self.assertIsNone(a[4])
        p=self.pair();self.assertEqual(a[1][:p.student_start-1].abs().sum().item(),0)
        self.assertGreater(a[1][p.student_start-1].abs().sum().item(),0)
        self.assertGreater(a[1][len(p.student_ids)-2].abs().sum().item(),0)
        self.assertEqual(a[1][-1].abs().sum().item(),0)
        self.assertEqual(a[5]['alignment_coverage'],1.)

    def test_chunk_matches_pinned_full_reference(self):
        torch.manual_seed(8);p=self.pair();k=self.kernels()
        sh=torch.randn(len(p.student_ids),len(self.st),requires_grad=True)
        th=torch.randn(len(p.teacher_ids),len(self.tt))
        sl=torch.tensor([[-100]*p.student_start+p.student_targets]);tl=torch.tensor([[-100]*p.teacher_start+p.teacher_targets])
        s_offsets=torch.tensor([[(0,0)]*p.student_start+p.student_offsets])
        t_offsets=torch.tensor([[(0,0)]*p.teacher_start+p.teacher_offsets])
        expected=k(sh[None],th[None],sl,tl,torch.tensor([p.student_ids]),torch.tensor([p.teacher_ids]),s_offsets,t_offsets)
        actual,_=chunked_gold(sh,th,nn.Identity(),nn.Identity(),p,k,3)
        torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
        self.assertEqual(k.crossentropy_weight,0.)
        self.assertEqual(k._vocab_mapping[self.tt.eos_token_id],self.st.eos_token_id)

    def test_same_vocab_equal_logits_zero_distillation(self):
        p=pair_example(self.row(),self.st,self.st)
        k=AlignedGOLD(self.st,self.st,D2Config());torch.manual_seed(1)
        targets=torch.randn(p.target_count,len(self.st),requires_grad=True)
        sh=torch.cat([torch.zeros(p.student_start-1,len(self.st)),targets,torch.zeros(1,len(self.st))])
        th=torch.cat([torch.zeros(p.teacher_start-1,len(self.st)),targets.detach(),torch.zeros(1,len(self.st))])
        value,_=chunked_gold(sh,th,nn.Identity(),nn.Identity(),p,k,2)
        self.assertAlmostEqual(value.item(),0.,places=6)

    def test_hidden_path_exact_and_gradient(self):
        torch.manual_seed(3)
        m=Transformer(TransformerConfig(vocab_size=32,d_model=16,n_layers=1,n_heads=2,n_kv_heads=1,ffn_dim=32,max_seq_len=16))
        x=torch.tensor([[1,2,3]])
        actual,_=m(x);features=m.forward_hidden(x)
        torch.testing.assert_close(m._vocabulary_logits(features),actual,atol=0,rtol=0)
        features.square().sum().backward();self.assertIsNotNone(m.token_embedding.weight.grad)

    def test_schedule_and_validation(self):
        c=D2Config();self.assertEqual(learning_rate(0,c),0.)
        self.assertEqual(learning_rate(.03*c.total_tokens,c),c.peak_lr)
        self.assertEqual(learning_rate(c.total_tokens,c),0.)
        self.assertEqual(learning_rate(2*c.total_tokens,c),0.)
        with self.assertRaises(ValueError):D2Config(temperature=0)
        with self.assertRaises(ValueError):D2Config(seed=5)

    def sampler(self):
        h=self.row(budget='high');z=self.row(budget='zero');l=self.row()
        az=self.row(kind='abstention',budget='zero');al=self.row(kind='abstention')
        return ReplaySampler(dict(high=.85,old=.15,pretrain=0.),[h],[l],{'z':z},
            {('abstention','zero'):{'a':az},('abstention','low'):{'a':al}})

    def test_checkpoint_resume_and_identity(self):
        torch.manual_seed(42);random.seed(42)
        m=Transformer(TransformerConfig(vocab_size=32,d_model=16,n_layers=1,n_heads=2,n_kv_heads=1,ffn_dim=32,max_seq_len=16))
        opt=torch.optim.AdamW(m.parameters(),lr=.001);sampler=self.sampler();identity=dict(recipe='test')
        def update():
            opt.zero_grad();loss=m(torch.tensor([[1,2,3]]))[0].square().mean();loss.backward();opt.step();sampler.next()
        update()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'latest.pt';save_checkpoint(p,m,opt,sampler,32,1,identity,'test')
            saved=torch.load(p,weights_only=True)
            update();expected=copy.deepcopy(m.state_dict());next_id=sampler.next()['example_id']
            restore(saved,m,opt,sampler,identity);update()
            for name,v in m.state_dict().items():torch.testing.assert_close(v,expected[name],rtol=0,atol=0)
            self.assertEqual(sampler.next()['example_id'],next_id)
            with self.assertRaises(ValueError):restore(saved,m,opt,sampler,dict(recipe='changed'))
            history=Path(td)/'history.jsonl';history.write_text(''.join(json.dumps(dict(optimizer_update=i))+'\n' for i in (1,2)))
            trim_history(history,1);self.assertEqual(len(history.read_text().splitlines()),1)



class D2SelectionTests(unittest.TestCase):
    def test_filtered_high_matches_full_audit_and_rejects_missing_rows(self):
        from SFT.distillation.off_policy_kd.filtering import selected_high_ids,filter_high
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'rows').mkdir()
            (root/'summary.json').write_text(json.dumps(dict(complete=True,full_bin=True,total=2,matches=1)))
            records=[dict(source_id='a',comparison=dict(status='compared',equal=True)),
                     dict(source_id='b',comparison=dict(status='compared',equal=False))]
            (root/'rows/0.json').write_text(json.dumps(dict(records=records)))
            ids,evidence=selected_high_ids(root/'summary.json')
            self.assertEqual(ids,{'a'});self.assertEqual(evidence['accepted_rows'],1)
            rows=[dict(source_id='a'),dict(source_id='b')]
            self.assertEqual(filter_high(rows,ids),[rows[0]])
            with self.assertRaises(ValueError):filter_high([rows[1]],ids)
            (root/'rows/1.json').write_text(json.dumps(dict(records=[records[0]])))
            with self.assertRaises(ValueError):selected_high_ids(root/'summary.json')

    def test_selected_initializer_and_only_requested_metrics(self):
        from SFT.distillation.off_policy_kd.config import INITIALIZER
        from SFT.distillation.off_policy_kd.metrics import evaluation_metrics
        self.assertIn('qwen-filtered-high-token-share-8m-20261215-v1',INITIALIZER)
        def row(i,correct,kind='sql',length=3):
            return dict(id=i,correct=correct,kind=kind,budget='low',thinking_tokens=length,
                format_adherent=True,length_adherent=True,abstention_detected=(kind=='abstention'))
        before=[row('a',True),row('b',False),row('c',True,'abstention')]
        after=[row('a',False),row('b',True),row('c',True,'abstention')]
        result=evaluation_metrics(after,before)
        self.assertEqual(result['sql/low']['correct_to_wrong'],1)
        self.assertEqual(result['sql/low']['wrong_to_correct'],1)
        self.assertEqual(result['sql/low']['sql_execution_accuracy'],.5)
        self.assertEqual(result['sql/low']['false_abstention'],0.)
        self.assertEqual(result['abstention/low']['abstention_correctness_proxy'],1.)
        self.assertEqual(result['sql/low']['reasoning_tokens_p90'],3)
        self.assertFalse(any('strict' in k or 'loss' in k for s in result.values() for k in s))
        with self.assertRaises(ValueError):evaluation_metrics(after[:-1],before)
        with self.assertRaises(ValueError):evaluation_metrics(after+[after[0]],before)


class Pass4Tests(unittest.TestCase):
    def test_any_correct_of_four_and_truncation_is_failure(self):
        from SFT.distillation.off_policy_kd.pass4 import aggregate_pass4
        rows=[]
        for key in ('a','b'):
            for i in range(4):
                rows.append(dict(original_id=key,candidate_index=i,kind='sql',budget='low',
                    correct=(i==2),truncated=(key=='b')))
        result=aggregate_pass4(rows)
        self.assertEqual(result['sql/low'],dict(pass_at_4=.5,n=2))
        with self.assertRaises(ValueError):aggregate_pass4(rows[:-1])
        with self.assertRaises(ValueError):aggregate_pass4(rows+[rows[0]])

    def test_candidate_budgets_and_kind_must_match(self):
        from SFT.distillation.off_policy_kd.pass4 import aggregate_pass4
        rows=[dict(original_id='a',candidate_index=i,kind='sql',budget='zero',correct=False,truncated=False) for i in range(4)]
        self.assertEqual(aggregate_pass4(rows)['sql/zero']['pass_at_4'],0.)
        rows[0]['budget']='high'
        with self.assertRaises(ValueError):aggregate_pass4(rows)
        rows[0]['kind']='abstention'
        with self.assertRaises(ValueError):aggregate_pass4(rows)


if __name__=='__main__':unittest.main()
