"""Preserve budget and route a single hint from the verifier outcome."""

import unittest

from SFT.distillation.self_distillation.prompt import (
    assemble_explained_answer, classify_attempt, retry_message,
)


class HintPromptTest(unittest.TestCase):
    def test_correct_sql_that_exceeds_budget_gets_a_format_repair(self):
        quality = {"generated_sql": "SELECT 1", "format_adherent": True, "length_adherent": False}
        outcome = classify_attempt(quality, {"status": "compared", "equal": True})
        self.assertEqual(outcome, "format_or_length")
        retry = retry_message("Thinking budget: low", "failed output", "low",
                              outcome, "SELECT 99", "", quality)
        self.assertTrue(retry.startswith("Thinking budget: low"))
        self.assertIn("at most 55 reasoning tokens", retry)
        self.assertIn("Keep the query", retry)
        self.assertNotIn("SELECT 99", retry)

    def test_wrong_result_uses_reference_for_one_retry_at_original_budget(self):
        quality = {"generated_sql": "SELECT 1", "format_adherent": True, "length_adherent": True}
        outcome = classify_attempt(quality, {"status": "compared", "equal": False})
        retry = retry_message("Thinking budget: zero", "wrong SQL", "zero",
                              outcome, "SELECT 2", "", quality)
        self.assertIn("SELECT 2", retry)
        self.assertIn("Do not include a thinking block.", retry)
        self.assertIn("<budget>zero</budget>", retry)


    def test_sql_first_assembly_keeps_the_verified_query(self):
        sql = "SELECT count(*) FROM orders"
        result = assemble_explained_answer("medium", sql, "Count the rows in orders.")
        self.assertEqual(result, "<budget>medium</budget>\n<think>\nCount the rows in orders.\n"
                                 "</think>\n<sql>\nSELECT count(*) FROM orders\n</sql>")
        self.assertNotIn("<think>", assemble_explained_answer("zero", sql, ""))
        with self.assertRaises(ValueError):
            assemble_explained_answer("medium", sql, "<sql>SELECT 2</sql>")
