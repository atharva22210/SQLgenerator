"""The same download may arrive twice, or a transfer may end mid-update."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from RL.local_training_dashboards.dashboard import read_updates, series


class DashboardHistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "metrics.jsonl"

    def read(self, pairs):
        self.path.write_text("\n".join(json.dumps(dict(optimizer_update=i, loss=v))
                                      for i, v in pairs))
        return read_updates(self.path)

    def test_overlapping_downloads_can_start_mid_run(self):
        rows = self.read([(9, .2), (8, .3), (9, .2)])
        self.assertEqual(series(rows), {"loss": [.3, .2]})

    def test_never_silently_pick_a_conflicting_update(self):
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.read([(9, .2), (9, .4)])

    def test_never_connect_a_line_across_a_gap(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            self.read([(9, .2), (11, .4)])

    def test_reject_nonfinite_loss(self):
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            series(self.read([(8, float("nan"))]))
