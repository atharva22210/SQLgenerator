import unittest

from RL.external_source_profile.business_pilot.run import matches_upstream
from RL.external_source_profile.business_pilot.sources import released_identity, shop_question, simple_query


class BusinessSourcePilotTests(unittest.TestCase):
    def test_publisher_intersection_requires_same_query_and_fixture(self):
        original = released_identity('How many orders?', 'SELECT COUNT(*) FROM orders;',
                                     'CREATE TABLE orders (id INT);')
        self.assertEqual(original, released_identity(
            'How many orders?', 'SELECT COUNT(*) FROM orders', 'CREATE TABLE orders (id INT)'))
        self.assertNotEqual(original, released_identity(
            'How many orders?', 'SELECT COUNT(*) FROM orders', 'CREATE TABLE orders (id BIGINT)'))
        self.assertNotEqual(original, released_identity(
            'How many orders?', 'SELECT COUNT(id) FROM orders', 'CREATE TABLE orders (id INT)'))

    def test_shop_scope_excludes_other_relations_and_keeps_date_anchor(self):
        _, table = simple_query('SELECT COUNT(*) FROM orders WHERE channel = "app"', 'sqlite')
        self.assertEqual(table, 'orders')
        with self.assertRaises(ValueError):
            simple_query('SELECT * FROM orders JOIN customers ON orders.customer_id = customers.customer_id',
                         'sqlite')
        with self.assertRaises(ValueError):
            simple_query('SELECT * FROM orders WHERE id IN (SELECT id FROM customers)', 'sqlite')
        self.assertEqual(shop_question('How many orders last month?'),
                         'How many orders last month? Use 2026-10-01 as today.')
        self.assertEqual(shop_question('How many orders in September 2026?'),
                         'How many orders in September 2026?')

    def test_scoped_answer_keeps_row_count_duplicates_and_order(self):
        row = dict(source='shop_sql', upstream_columns=2, upstream_ordered=False,
                   upstream_rows=[['2026-01-30', 2], ['2026-01-30',2], ['2026-02-02', None]])
        actual = dict(columns=2, rows=[[['date','2026-02-02'],['null','']],
                                       [['date','2026-01-30'],['number','2']],
                                       [['date','2026-01-30'],['number','2.000000001']]])
        self.assertTrue(matches_upstream(row, actual))
        self.assertFalse(matches_upstream(dict(row, upstream_ordered=True), actual))
        self.assertFalse(matches_upstream(row, dict(actual, rows=actual['rows'][:2])))


if __name__ == '__main__':
    unittest.main()
