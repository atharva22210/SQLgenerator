"""Check that adapting the historical SQL panel preserves its fixtures."""
import unittest

from SFT.distillation.qwen_off_policy_forward_kl.evaluate import (
    FULL_SFT_COUNTS,
    archived_sql_fixtures,
)


class FullQwenEvalPanelTest(unittest.TestCase):
    def test_legacy_fixture_keys_survive_and_zero_is_retained(self):
        rows = [
            {"index": index, "budget": budget, "context": "fixture", "reference": "SELECT 1"}
            for index, budget in enumerate(
                budget for budget, count in FULL_SFT_COUNTS.items() for _ in range(count)
            )
        ]
        adapted = archived_sql_fixtures(rows)
        self.assertEqual(len(adapted), 3637)
        self.assertEqual(len({row["id"] for row in adapted}), 3637)
        for old, new in zip(rows, adapted, strict=True):
            self.assertEqual(old, {key: new[key] for key in old})
        with self.assertRaises(ValueError):
            archived_sql_fixtures(rows[:-1])
