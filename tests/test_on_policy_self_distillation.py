import unittest

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from SFT.distillation.on_policy_self_distillation.hints import build_teacher_messages
from SFT.distillation.on_policy_self_distillation.metrics import (
    nll_metrics, predictor_slice, response_regions,
)


class HintTests(unittest.TestCase):
    def setUp(self):
        self.user = (
            "Thinking budget: low\n\nSchema:\n"
            "CREATE TABLE employees (dept INT, salary INT, name TEXT); "
            "CREATE TABLE managers (dept INT);\n\nQuestion:\nFind large departments."
        )

    def test_hints_preserve_question_and_mask_reference_values(self):
        messages, status = build_teacher_messages(
            self.user, "SELECT e.dept FROM employees e "
            "WHERE e.salary > 123456 GROUP BY e.dept HAVING COUNT(*) > 8",
        )
        self.assertEqual(status, "columns_pruned")
        self.assertNotIn("managers", messages["schema"])
        self.assertNotIn("name TEXT", messages["schema"])
        self.assertIn("salary INT", messages["schema"])
        self.assertTrue(messages["schema"].endswith("Find large departments."))
        for name in ("operations", "skeleton"):
            ordinary, hint = messages[name].split("Find large departments.", 1)
            self.assertEqual(ordinary + "Find large departments.", self.user)
            for leaked in ("employees", "salary", "123456"):
                self.assertNotIn(leaked, hint)
            self.assertIn("HAVING", hint)

    def test_skeleton_masks_mysql_literals_and_drops_reference_comments(self):
        messages, _ = build_teacher_messages(
            self.user, "SELECT X'face', b'101', N'secret' FROM employees /* hidden */",
        )
        hint = messages["skeleton"].split("Find large departments.", 1)[1]
        for leaked in ("face", "101", "secret", "hidden */"):
            self.assertNotIn(leaked, hint)
        self.assertIn("SELECT ?, ?, ? FROM ?", hint)

    def test_cte_alias_does_not_keep_a_same_named_physical_table(self):
        messages, _ = build_teacher_messages(
            self.user, "WITH managers AS (SELECT dept FROM employees) SELECT dept FROM managers"
        )
        self.assertIn("employees", messages["schema"])
        self.assertNotIn("managers", messages["schema"])

    def test_window_is_a_clause_and_aggregate_is_an_operation(self):
        messages, _ = build_teacher_messages(
            self.user, "SELECT SUM(salary) OVER (PARTITION BY dept) FROM employees",
        )
        self.assertTrue(messages["operations"].endswith("SELECT, SUM, WINDOW"))

    def test_using_preserves_join_columns(self):
        messages, status = build_teacher_messages(
            self.user, "SELECT employees.salary FROM employees JOIN managers USING (dept)",
        )
        self.assertEqual(status, "already_relevant")
        self.assertEqual(messages["schema"], self.user)


class PrefixMetricsTests(unittest.TestCase):
    def test_prompt_offsets_predict_the_same_answer(self):
        self.assertEqual(list(range(8))[predictor_slice(5, 3)], [4, 5, 6])
        self.assertEqual(list(range(12))[predictor_slice(9, 3)], [8, 9, 10])

    def test_regions_keep_truncated_tokens_and_eos(self):
        # Model-like vocabulary with atomic think and SQL tags. Budget labels
        # use three explicit tokens here to exercise multi-token matching.
        strings = ["[EOS]", "[UNK]", "<think>", "</think>", "<sql>", "</sql>",
                   "<budget>", "low", "</budget>", "reason", "SELECT"]
        tokenizer = Tokenizer(WordLevel({word: i for i, word in enumerate(strings)}, unk_token="[UNK]"))

        class SplitBudget:
            def encode(self, text, add_special_tokens=False):
                text = text.replace("<budget>low</budget>", "<budget> low </budget>")
                return tokenizer.encode(text, add_special_tokens=add_special_tokens)

            def decode(self, ids, skip_special_tokens=False):
                return tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

        tokenizer.pre_tokenizer = WhitespaceSplit()
        self.assertEqual(response_regions(SplitBudget(), [6, 7, 8, 2, 9, 3, 4, 10]),
                         ["budget"] * 3 + ["think_open", "thinking", "think_close", "sql_open", "sql"])
        self.assertEqual(response_regions(SplitBudget(), [4, 10, 5, 0]),
                         ["sql_open", "sql", "sql_close", "eos"])

    def test_nll_changes_use_the_same_token_denominator(self):
        rows = [dict(budget="zero", execution="sql_failure",
                     nll={"sql": {"ordinary": [2., 4.], "schema": [1., 2.],
                                  "operations": [2., 4.], "skeleton": [5., 5.]}})]
        sql = nll_metrics(rows)["all"]["sql"]
        self.assertEqual(sql["tokens"], 2)
        self.assertEqual(sql["delta_nll"]["schema"], -1.5)
        self.assertEqual(sql["delta_nll"]["skeleton"], 2.)
