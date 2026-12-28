"""Protect the task-level contamination gate across budgets and exports."""
import unittest
from RL.qwen_unused_curriculum.provenance import novel_tasks, task_key


class ProvenanceTests(unittest.TestCase):
    def row(self, sid, budget="zero", question="Count cats", schema="CREATE TABLE cats (id INT)"):
        return dict(source_id=sid, budget=budget, question=question, schema=schema)

    def test_budget_variants_count_once(self):
        self.assertEqual(len(novel_tasks([self.row("1"), self.row("1", "high")], set(), set())), 1)

    def test_different_source_id_does_not_evade_content_exclusion(self):
        key = task_key("COUNT  cats", "create table CATS(id int)")
        self.assertEqual(novel_tasks([self.row("99")], set(), {key}), [])

    def test_admitted_or_heldout_source_is_excluded_under_every_budget(self):
        self.assertEqual(novel_tasks([self.row("1", "medium")], {"1"}, set()), [])

    def test_different_schema_remains_distinct(self):
        rows = [self.row("1"), self.row("2", schema="CREATE TABLE cats (name TEXT)")]
        self.assertEqual(len(novel_tasks(rows, set(), set())), 2)
