"""Exact tiny-vocabulary oracles for the approximate cross-tokenizer objective."""
from pathlib import Path
import random
import json
import tempfile
import unittest
from unittest.mock import patch
import torch
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
from SFT.distillation.sequence_level.paths import VocabularyIndex,InvalidText,estimate_text_log_probability
from SFT.distillation.sequence_level.objectives import (
    Rollout,sample_rollout,score_response,differentiable_forward_loss,reverse_policy_loss,transformed_rewards,
)
from SFT.distillation.sequence_level.models import CausalScorer
from SFT.distillation.sequence_level.config import Config
from SFT.distillation.off_policy_kd.checkpoint import save_checkpoint,restore
from model.transformer_35m import Transformer,TransformerConfig

class Tokenizer:
    def __init__(self,pieces=(b'a',b'b',b'ab'),canonical=(3,)):
        alphabet=bytes_to_unicode()
        self.vocab={'<eos>':0};self.all_special_ids=[0];self.canonical_ids=list(canonical)
        for i,p in enumerate(pieces,1):self.vocab[''.join(alphabet[x] for x in p)]=i
    def get_vocab(self):return self.vocab
    def encode(self,text,add_special_tokens=False):return self.canonical_ids

class ToyScorer:
    context=128
    def __init__(self):
        self.parameter=torch.tensor([.1,.5,-.2,.8],requires_grad=True);self.calls=[]
    def distribution(self,history):
        # Different tokenizations at the same byte offset have different causal
        # predictions; an offset-only merge would give the wrong EOS mass.
        offset=torch.tensor([.1*len(history),0.,.2 if history[-1:]==(2,) else 0.,0.])
        return (self.parameter+offset).log_softmax(-1)
    def next_log_probs(self,histories):
        self.calls.extend(histories);return [self.distribution(h).detach() for h in histories]
    def path_log_prob(self,prompt,content,eos):
        seq=tuple(prompt);terms=[]
        for token in tuple(content)+(eos,):
            terms.append(self.distribution(seq)[token]);seq+=(token,)
        return torch.stack(terms).sum()
    def clear(self):pass

class SequenceTests(unittest.TestCase):
    def setUp(self):self.index=VocabularyIndex(Tokenizer(),0);self.scorer=ToyScorer()

    def test_mass_equals_exhaustive_paths_with_eos_and_no_renormalization(self):
        result=estimate_text_log_probability(self.scorer,self.index,(9,),b'ab',3,16,[(1,2),(1,2)])
        expected=torch.logsumexp(torch.stack([self.scorer.path_log_prob((9,),p,0) for p in [(3,),(1,2)]]),0)
        self.assertAlmostEqual(result.log_mass,float(expected.detach()),places=6)
        self.assertEqual({p.ids for p in result.paths},{(3,),(1,2)})
        self.assertEqual(result.discovered_paths,2)
        # Probability includes the model's unconstrained vocabulary denominator.
        self.assertLess(result.log_mass,-.5)
        self.assertIn((9,3),self.scorer.calls);self.assertIn((9,1,2),self.scorer.calls)

    def test_canonical_is_not_search_k1_and_actual_path_is_always_scored(self):
        index=VocabularyIndex(Tokenizer(canonical=(1,2)),0)
        canonical=estimate_text_log_probability(self.scorer,index,(9,),b'ab',1,16,search=False)
        searched=estimate_text_log_probability(self.scorer,index,(9,),b'ab',1,16,[(1,2)])
        self.assertEqual(canonical.paths[0].ids,(1,2))
        self.assertEqual(searched.paths[0].ids,(3,))
        self.assertAlmostEqual(searched.sampled_log_probability,canonical.log_mass,places=6)
        self.assertGreater(searched.log_mass,canonical.log_mass)

    def test_utf8_split_bytes_and_literal_special_tags(self):
        t=Tokenizer((b'\xc3',b'\xa9','é'.encode()),canonical=(1,2));idx=VocabularyIndex(t,0)
        self.assertEqual(idx.canonical('é'.encode()),(1,2))
        self.assertEqual(idx.raw_bytes((1,2)),'é'.encode())
        self.assertEqual(set(idx.matching('é'.encode(),0)),{1,3})
        with self.assertRaises(InvalidText):idx.canonical(b'\xc3')
        t.vocab['<sql>']=4;t.all_special_ids.append(4)
        idx=VocabularyIndex(t,0);self.assertEqual(idx.raw_bytes((4,)),b'<sql>')
        self.assertNotIn(0,idx.pieces)
        with self.assertRaises(InvalidText):idx.raw_bytes((0,))

    def test_invalid_canonical_or_required_path_never_changes_target(self):
        with self.assertRaises(InvalidText):estimate_text_log_probability(self.scorer,self.index,(9,),b'a')
        with self.assertRaises(InvalidText):estimate_text_log_probability(self.scorer,self.index,(9,),b'ab',required_paths=[(1,)])

    def test_empty_response_scores_its_real_eos(self):
        idx=VocabularyIndex(Tokenizer(canonical=()),0)
        value=estimate_text_log_probability(self.scorer,idx,(9,),b'')
        self.assertAlmostEqual(value.log_mass,float(self.scorer.distribution((9,))[0].detach()))

    def test_forward_gradient_is_logsumexp_over_paths(self):
        mass=estimate_text_log_probability(self.scorer,self.index,(9,),b'ab')
        loss=differentiable_forward_loss(self.scorer,(9,),mass,0);loss.backward()
        grad=self.scorer.parameter.grad.clone();self.scorer.parameter.grad=None
        expected=-torch.logsumexp(torch.stack([self.scorer.path_log_prob((9,),p,0) for p in [(3,),(1,2)]]),0)
        expected.backward();torch.testing.assert_close(grad,self.scorer.parameter.grad)

    def test_reverse_gradient_uses_actual_path_and_detached_reward(self):
        path=torch.tensor([-2.,-3.],requires_grad=True);rewards=torch.tensor([4.,-5.],requires_grad=True)
        loss=reverse_policy_loss(path,rewards,['a','b']);loss.backward()
        torch.testing.assert_close(path.grad,torch.tensor([-2.,2.5]));self.assertIsNone(rewards.grad)
        with self.assertRaises(ValueError):transformed_rewards(rewards,['a','b'],loo=True)
        torch.testing.assert_close(transformed_rewards(rewards,['a','a'],loo=True),torch.tensor([9.,-9.]))

    def test_truncation_never_adds_eos_and_zero_cap_configuration_rejected(self):
        class NoEOS(ToyScorer):
            def next_log_probs(self,hs):return [torch.tensor([-float('inf'),0.,-float('inf'),-float('inf')]) for h in hs]
        result=sample_rollout(NoEOS(),(9,),0,3)
        self.assertEqual(result.ids,(1,1,1));self.assertTrue(result.truncated)
        with self.assertRaises(InvalidText):score_response(self.scorer,self.scorer,self.index,self.index,(9,),(9,),result,Config())
        with self.assertRaises(ValueError):Config(max_new_tokens=0)

    def test_mode_c_is_detached_and_canonical_modes_are_explicit(self):
        for direction in ('forward','reverse'):
            for mode in ('A','B','C'):
                s,t,m=score_response(self.scorer,ToyScorer(),self.index,self.index,(9,),(9,),Rollout((1,2,0),False),Config(direction=direction,mode=mode,num_paths=3,beam_width=16))
                self.assertIsInstance(m['reward'],float)
                if mode=='A':
                    self.assertEqual(s.paths[0].ids,(1,2) if direction=='reverse' else (3,))
                    self.assertEqual(t.paths[0].ids,(3,) if direction=='reverse' else (1,2))
                if mode=='C':self.assertEqual(len(s.paths),2);self.assertEqual(len(t.paths),2)

    def native(self):
        return Transformer(TransformerConfig(vocab_size=16,d_model=8,n_layers=1,n_heads=2,n_kv_heads=1,ffn_dim=16,max_seq_len=32))

    def test_native_scoring_matches_response_only_cross_entropy_and_gradient(self):
        model=self.native();scorer=CausalScorer(model,native=True,context=32)
        actual=scorer.path_log_prob((1,2),(3,4),0)
        logits,_=model(torch.tensor([[1,2,3,4]]));targets=torch.tensor([3,4,0])
        expected=logits[0,1:].log_softmax(-1).gather(-1,targets[:,None]).sum()
        torch.testing.assert_close(actual,expected);actual.backward()
        self.assertIsNotNone(model.token_embedding.weight.grad)
        with self.assertRaises(InvalidText):scorer.path_log_prob(tuple(range(32)),(2,),0)

    def test_hf_cache_siblings_are_independent_and_clear_on_update(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM
        cfg=Qwen2Config(vocab_size=16,hidden_size=8,intermediate_size=16,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=32)
        model=Qwen2ForCausalLM(cfg).eval();scorer=CausalScorer(model,context=32)
        scorer.next_log_probs([(1,2)])
        actual=scorer.next_log_probs([(1,2,3),(1,2,4)])
        for history,value in zip([(1,2,3),(1,2,4)],actual):
            with torch.no_grad():expected=model(torch.tensor([history]),use_cache=False).logits[0,-1].log_softmax(-1)
            torch.testing.assert_close(value,expected,atol=1e-6,rtol=1e-5)
        self.assertEqual(scorer.cache[(1,2)][1].get_seq_length(),2)
        scorer.clear();self.assertFalse(scorer.cache)

    def test_both_training_arms_update_only_student_with_fresh_draws(self):
        from SFT.distillation.sequence_level.train import update
        for direction in ('forward','reverse'):
            torch.manual_seed(4)
            sm,tm=self.native(),self.native();tm.requires_grad_(False)
            student=CausalScorer(sm,native=True,context=32);teacher=CausalScorer(tm,native=True,context=32)
            optimizer=torch.optim.AdamW(sm.parameters(),lr=2e-5)
            row=dict(input_ids=[9,3,0],assistant_spans=[dict(start=1,stop=3)],
                     example_id='example',kind='sql',budget='zero')
            class Sampler:
                def next(self):return row
            before=sm.token_embedding.weight.detach().clone();teacher_before=tm.token_embedding.weight.detach().clone()
            cfg=Config(direction=direction,prompts_per_update=1,rollouts_per_prompt=2,max_new_tokens=3)
            with patch('SFT.distillation.qwen_off_policy_forward_kl.run.user_text',return_value='same schema and question'), \
                 patch('SFT.distillation.sequence_level.train.teacher_prompt',return_value=[9]), \
                 patch('SFT.distillation.sequence_level.train.sample_rollout',return_value=Rollout((3,0),False)) as draw:
                result,records=update(student,teacher,self.index,self.index,Sampler(),cfg,optimizer,torch.Generator())
            self.assertEqual(draw.call_count,2);self.assertTrue(result['updated'])
            self.assertFalse(torch.equal(before,sm.token_embedding.weight))
            torch.testing.assert_close(teacher_before,tm.token_embedding.weight)
            self.assertTrue(all(p.grad is None for p in tm.parameters()))
            self.assertEqual(records[0]['sampled_response_ids'],[3,0])
            self.assertFalse(student.cache);self.assertFalse(teacher.cache)

    def test_all_truncated_draws_never_step_and_loo_never_uses_own_reward(self):
        from SFT.distillation.sequence_level.train import update
        sm,tm=self.native(),self.native();tm.requires_grad_(False)
        student=CausalScorer(sm,native=True,context=32);teacher=CausalScorer(tm,native=True,context=32)
        row=dict(input_ids=[9,3,0],assistant_spans=[dict(start=1,stop=3)],example_id='example',kind='sql',budget='zero')
        class Sampler:
            def next(self):return row
        optimizer=torch.optim.AdamW(sm.parameters(),lr=2e-5)
        with patch('SFT.distillation.qwen_off_policy_forward_kl.run.user_text',return_value='user'), \
             patch('SFT.distillation.sequence_level.train.teacher_prompt',return_value=[9]), \
             patch('SFT.distillation.sequence_level.train.sample_rollout',return_value=Rollout((1,1,1),True)), \
             patch.object(optimizer,'step') as step:
            result,records=update(student,teacher,self.index,self.index,Sampler(),Config(prompts_per_update=1,max_new_tokens=3),optimizer,torch.Generator())
        self.assertFalse(result['updated']);self.assertEqual(records,[]);step.assert_not_called()
        self.assertEqual(result['truncated'],1)

    def test_report_keeps_pass4_separate_from_greedy_and_pairs_forgetting(self):
        from SFT.distillation.sequence_level.report import write_report
        row=dict(id='p',kind='sql',budget='zero',thinking_tokens=0,format_adherent=True,
                 length_adherent=True,correct=False,abstention_detected=False)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'after';base=Path(tmp)/'before';sampled=Path(tmp)/'after-pass4'
            for folder in (root,base,sampled):folder.mkdir()
            (root/'scored.json').write_text(json.dumps([row]))
            (base/'scored.json').write_text(json.dumps([dict(row,correct=True)]))
            candidates=[dict(row,original_id='p',candidate_index=i,correct=i==3,truncated=False) for i in range(4)]
            (sampled/'scored.json').write_text(json.dumps(candidates))
            result=write_report(root,base,Path(tmp)/'report')['metrics']['sql/zero']
            self.assertEqual(result['sql_execution_accuracy'],0.)
            self.assertEqual(result['pass_at_4'],1.)
            self.assertEqual(result['correct_to_wrong'],1)
            self.assertTrue((Path(tmp)/'report'/'metrics.csv').exists())

    def test_default_is_single_path_without_beam_search(self):
        cfg=Config()
        self.assertEqual((cfg.mode,cfg.num_paths,cfg.beam_width),('A',1,1))
        with patch('SFT.distillation.sequence_level.paths.estimate_text_log_probability',wraps=estimate_text_log_probability):
            student=ToyScorer();teacher=ToyScorer()
            sm,tm,_=score_response(student,teacher,self.index,self.index,(9,),(9,),Rollout((1,2,0),False),cfg)
        self.assertEqual(len(sm.paths),1);self.assertEqual(len(tm.paths),1)
        self.assertEqual(student.calls,[]);self.assertEqual(teacher.calls,[])

    def test_high35_quota_and_weighted_sampler_resume(self):
        from SFT.distillation.sequence_level.train import next_sql_budget,PromptSampler
        from types import SimpleNamespace
        counts=[0]*4
        for _ in range(20):counts[next_sql_budget(counts)]+=1
        self.assertEqual(counts,[3,5,5,7])
        class SQL:
            def __init__(self):self.cursor=0;self.pools=[[dict(kind='sql',budget=b,id=f'{b}{i}') for i in range(10)] for b in ('zero','low','medium','high')]
            def state_dict(self):return dict(cursor=self.cursor)
            def load_state_dict(self,state):self.cursor=state['cursor']
        def sampler():
            s=PromptSampler.__new__(PromptSampler);s.sql=SQL();s.sql_counts=[0]*4;s.rng=random.Random(42)
            s.abstention=[dict(kind='abstention',budget='zero',id='a')];return s
        s=sampler()
        for _ in range(49):s.next()
        state=s.state_dict();expected=[s.next() for _ in range(100)]
        restored=sampler();restored.load_state_dict(state)
        self.assertEqual([restored.next() for _ in range(100)],expected)
        with self.assertRaises(ValueError):restored.load_state_dict(dict(sql={'cursor':0},rng=random.Random(42).getstate()))

    def test_token_schedule_warmup_and_full_horizon(self):
        cfg=Config(total_tokens=2_000_000)
        self.assertEqual(cfg.lr_at_tokens(0),0.)
        self.assertAlmostEqual(cfg.lr_at_tokens(60_000),2e-5)
        self.assertGreater(cfg.lr_at_tokens(250_000),1.9e-5)
        self.assertAlmostEqual(cfg.lr_at_tokens(2_000_000),2e-6)
        with self.assertRaises(ValueError):Config().lr_at_tokens(1)

    def test_token_stop_resume_keeps_schedule_and_immutable_snapshot(self):
        from dataclasses import asdict
        from types import SimpleNamespace
        from torch import nn
        from SFT.distillation.sequence_level.train import train_local
        cfg=Config(total_tokens=16,updates=1)
        identity=dict(settings=asdict(cfg));student=self.native()
        teacher=nn.Linear(4,4);teacher.config=SimpleNamespace(max_position_embeddings=32)
        teacher.requires_grad_(False)
        class Sampler:
            def __init__(self):self.cursor=0
            def next(self):self.cursor+=1;return dict(id=self.cursor)
            def state_dict(self):return dict(cursor=self.cursor)
            def load_state_dict(self,s):self.cursor=s['cursor']
        def fake_update(s,t,si,ti,sampler,config,optimizer,draw,learning_rate):
            sampler.next()
            for g in optimizer.param_groups:g['lr']=learning_rate(4)
            optimizer.zero_grad(set_to_none=True)
            s.model.token_embedding.weight.sum().backward();optimizer.step()
            return dict(updated=True,source_input_tokens=4),[]
        with tempfile.TemporaryDirectory() as tmp, patch('SFT.distillation.sequence_level.train.update',side_effect=fake_update),patch('SFT.distillation.sequence_level.train.generation_probe',return_value=[]):
            sampler=Sampler()
            first=train_local(cfg,identity,tmp,student,teacher,self.index,self.index,sampler,stop_tokens=6)
            self.assertEqual((first['source_input_tokens'],first['updates']),(8,2))
            snapshot=Path(first['checkpoint']);original=snapshot.read_bytes()
            history=[json.loads(x) for x in (Path(tmp)/'history.jsonl').read_text().splitlines()]
            self.assertAlmostEqual(history[-1]['lr'],cfg.lr_at_tokens(8))
            continued=train_local(cfg,identity,tmp,student,teacher,self.index,self.index,Sampler(),stop_tokens=16)
            self.assertEqual((continued['source_input_tokens'],continued['updates']),(16,4))
            self.assertEqual(snapshot.read_bytes(),original)
            reviewed=train_local(cfg,identity,tmp,student,teacher,self.index,self.index,Sampler(),stop_tokens=6)
            self.assertEqual((reviewed['source_input_tokens'],reviewed['updates']),(8,2))
            final=torch.load(continued['checkpoint'],weights_only=True)
            self.assertEqual(final['sampler']['cursor'],4)
            with self.assertRaises(ValueError):train_local(cfg,identity,tmp,student,teacher,self.index,self.index,sampler,stop_tokens=17)

    def test_output_cap_migration_preserves_progress_and_rejects_other_changes(self):
        import copy,hashlib
        from SFT.distillation.sequence_level.resume import migrate_output_cap
        def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'old';dest=Path(tmp)/'new';source.mkdir()
            identity=dict(settings=dict(max_new_tokens=512,total_tokens=2_000_000,learning_rate=2e-5))
            state=dict(identity=identity,run_id='old',update=195,tokens=191493,
                model={'weight':torch.tensor([3.])},optimizer={'step':195},sampler={'cursor':780},torch_rng=torch.get_rng_state())
            torch.save(state,source/'latest.pt');original=digest(source/'latest.pt')
            new=copy.deepcopy(identity);new['settings']['max_new_tokens']=1536
            record=migrate_output_cap(source,dest,new,digest)
            resumed=torch.load(dest/'latest.pt',weights_only=True)
            self.assertEqual((resumed['tokens'],resumed['update']),(191493,195))
            self.assertEqual(resumed['optimizer'],state['optimizer']);self.assertEqual(resumed['sampler'],state['sampler'])
            torch.testing.assert_close(resumed['torch_rng'],state['torch_rng'])
            self.assertEqual(resumed['identity'],new);self.assertEqual(digest(source/'latest.pt'),original)
            resumed['update']=196;torch.save(resumed,dest/'latest.pt')
            migrate_output_cap(source,dest,new,digest)
            self.assertEqual(torch.load(dest/'latest.pt',weights_only=True)['update'],196)
            bad=copy.deepcopy(new);bad['settings']['learning_rate']=1e-4
            with self.assertRaises(ValueError):migrate_output_cap(source,Path(tmp)/'bad',bad,digest)

    def test_schedule_has_one_locked_lr_and_valid_boundaries(self):
        cfg=Config(updates=100)
        self.assertEqual(cfg.lr_at(0),0.);self.assertAlmostEqual(cfg.lr_at(3),2e-5)
        self.assertAlmostEqual(cfg.lr_at(100),2e-6)
        with self.assertRaises(ValueError):Config(learning_rate=1e-4)
        with self.assertRaises(ValueError):Config(loo_baseline=True)
        with self.assertRaises(ValueError):Config(direction='forward',normalize_rewards=True)

    def test_shared_checkpoint_restores_optimizer_sampler_and_rng(self):
        model=self.native();optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5)
        class Sampler:
            def __init__(self):self.cursor=7
            def state_dict(self):return dict(cursor=self.cursor)
            def load_state_dict(self,s):self.cursor=s['cursor']
        sampler=Sampler();identity={'settings':{'direction':'reverse'}}
        loss=model(torch.tensor([[1,2]]))[0].sum();loss.backward();optimizer.step()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'latest.pt';save_checkpoint(path,model,optimizer,sampler,123,1,identity,'test')
            state=torch.load(path,weights_only=True);next_draw=torch.rand(2);python_draw=random.random()
            sampler.cursor=99
            tokens,step=restore(state,model,optimizer,sampler,identity)
            self.assertEqual((tokens,step,sampler.cursor),(123,1,7))
            torch.testing.assert_close(torch.rand(2),next_draw);self.assertEqual(random.random(),python_draw)
            self.assertTrue(optimizer.state)

if __name__=='__main__':unittest.main()
