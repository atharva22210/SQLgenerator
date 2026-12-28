import unittest
from RL.schema_retrieval_screen.schema import documents,retrieve,render


class RetrievalScreenTests(unittest.TestCase):
    def test_label_free_retrieval_preserves_selected_columns(self):
        ddl='CREATE TABLE d.projects(id INT PRIMARY KEY,title TEXT); CREATE TABLE d.staff(id INT PRIMARY KEY,name TEXT);'
        docs=documents(ddl)
        chosen,trace=retrieve(docs,'How many projects exist?')
        self.assertEqual([d['table'] for d in chosen],['projects'])
        self.assertFalse(trace['fallback_full_schema'])
        text=render(chosen)
        self.assertIn('`title` TEXT',text)
        self.assertNotIn('CREATE TABLE `d`.',text)

    def test_no_match_falls_back_without_answer_labels(self):
        docs=documents('CREATE TABLE d.t(id INT);')
        chosen,trace=retrieve(docs,'zzzzzz')
        self.assertEqual(chosen,docs)
        self.assertTrue(trace['fallback_full_schema'])
