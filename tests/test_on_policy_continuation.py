import unittest

from SFT.distillation.on_policy_self_distillation.continuation import (
    DRAWS, sql_cuts, summarize,
)


class CutTests(unittest.TestCase):
    def test_cuts_preserve_the_exact_student_tokens_before_the_sql_tag(self):
        ids = [100, 101, 400] + list(range(20)) + [401, 0]
        cuts = sql_cuts(ids, open_id=400, close_id=401)
        self.assertEqual(cuts, {25: (8, 20), 50: (13, 20), 75: (18, 20)})
        self.assertEqual(ids[:cuts[50][0]], [100, 101, 400] + list(range(10)))

    def test_missing_duplicate_or_short_blocks_are_excluded(self):
        for ids in ([400, 1, 2, 3, 4], [400, 400, 1, 2, 3, 4, 401],
                    [400, 1, 2, 401], [401, 400, 1, 2, 3, 4]):
            with self.subTest(ids=ids):
                self.assertEqual(sql_cuts(ids, open_id=400, close_id=401), {})


class RecoveryTests(unittest.TestCase):
    def test_weak_match_counts_as_a_recovery_only_in_the_raw_total(self):
        keys = [dict(id=f"row:25:{draw}", source_id="row", cut=25, draw=draw)
                for draw in range(DRAWS)]

        def scored(weak_recovery):
            return [
                dict(id=key["id"], stop="stop", outcome="wrong_result",
                     quality=dict(format_adherent=True, length_adherent=True),
                     verdict=dict(equal=weak_recovery and i == 0, both_empty=i == 0))
                for i, key in enumerate(keys)
            ]

        counts = summarize({"ordinary": scored(False), "schema": scored(True)}, keys)["by_cut"][25]
        self.assertEqual(counts["schema"]["draws"], DRAWS)
        self.assertEqual(counts["schema"]["sql"], 1)
        self.assertEqual(counts["schema"]["any_sql"], 1)
        self.assertEqual(counts["schema"]["any_informative"], 0)
        self.assertEqual(counts["paired"]["gains"], 1)
        self.assertEqual(counts["paired"]["informative_gains"], 0)
