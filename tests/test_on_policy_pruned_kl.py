import unittest

from SFT.distillation.on_policy_self_distillation.train import batch_for_update, cosine_ratio, response_ids
from SFT.distillation.on_policy_self_distillation.metrics import BUDGETS


class PrunedKLTrainingTests(unittest.TestCase):
    def test_schedule_joins_warmup_and_decay(self):
        self.assertEqual(cosine_ratio(0, 1000), 0.)
        self.assertEqual(cosine_ratio(30, 1000), 1.)
        self.assertGreater(cosine_ratio(31, 1000), .99)
        self.assertEqual(cosine_ratio(1000, 1000), .1)
        self.assertEqual(cosine_ratio(1100, 1000), .1)

    def test_generation_keeps_only_the_real_eos(self):
        self.assertEqual(response_ids([5, 1, 0, 0, 0]), [5, 1, 0])
        self.assertEqual(response_ids([5, 1, 3]), [5, 1, 3])

    def test_next_update_is_reproducible_after_resume(self):
        pools = {budget: [dict(id=f"{budget}:{index}") for index in range(5)] for budget in BUDGETS}
        initial = batch_for_update(pools, 0, 3)
        uninterrupted = batch_for_update(pools, 1, 3)
        resumed = batch_for_update(pools, 1, 3)
        self.assertEqual(resumed, uninterrupted)
        for start in range(0, 12, 3):
            first_epoch = initial[start:start + 3] + resumed[start:start + 2]
            self.assertEqual(len({item["id"] for item in first_epoch}), 5)
