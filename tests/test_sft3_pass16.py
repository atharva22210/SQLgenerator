"""Pass@16 requires16 real samples; unknown rewards are never silently zero."""
from copy import deepcopy
import unittest
from SFT.easy_medium_curriculum.pass16_evaluation.metrics import combine,summarize


def group(identity,seed,prefix,rewards):
    return dict(example_id=identity,prompt_ids=[3,4],seed=seed,budget='zero',temperature=1.,
                rollouts=[dict(rollout_id=f'{prefix}:{i}',reward=r,response='same SQL is allowed') for i,r in enumerate(rewards)])


class Pass16Tests(unittest.TestCase):
    def test_merge_preserves_original_and_allows_matching_sql(self):
        old=[group('x',1,'old',[0]*8)];new=[group('x',2,'new',[0]*7+[1])];saved=deepcopy(old)
        merged=combine(old,new)
        self.assertEqual(old,saved);self.assertEqual(len(merged[0]['rollouts']),16)
        self.assertEqual(summarize(merged)['complete_group_pass_at_k']['16'],1.)

    def test_unknown_bounds_and_known_success(self):
        old=[group('x',1,'a',[0]*8),group('y',3,'b',[1]+[0]*7)]
        new=[group('x',2,'c',[None]+[0]*7),group('y',4,'d',[None]+[0]*7)]
        result=summarize(combine(old,new));bounds=result['full_population_pass_at_k_bounds']['16']
        self.assertEqual(bounds,dict(lower=.5,upper=1.));self.assertEqual(result['unresolved_pass16_groups'],1)
        self.assertEqual(result['fully_scored_groups'],0)

    def test_seed_prompt_and_duplicate_id_guards(self):
        old=[group('x',1,'a',[0]*8)];new=[group('x',1,'b',[0]*8)]
        with self.assertRaises(ValueError):combine(old,new)
        new[0]['seed']=2;new[0]['prompt_ids']=[5]
        with self.assertRaises(ValueError):combine(old,new)
        new[0]['prompt_ids']=[3,4];new[0]['rollouts'][0]['rollout_id']='a:0'
        with self.assertRaises(ValueError):combine(old,new)

    def test_unbiased_pass_one_and_no_extrapolation_from_eight(self):
        merged=combine([group('x',1,'a',[0]*8)],[group('x',2,'b',[1]+[0]*7)])
        self.assertEqual(summarize(merged)['complete_group_pass_at_k']['1'],1/16)
        with self.assertRaises(ValueError):summarize([group('x',1,'a',[0]*8)])


if __name__=='__main__':unittest.main()
