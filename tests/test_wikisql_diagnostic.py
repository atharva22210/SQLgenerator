import unittest

import sqlglot
from sqlglot import exp

from RL.external_source_profile.wikisql_diagnostic.rename import column_names, renamed_inserts, renamed_record

QUOTE = chr(96)


class WikiSQLDiagnosticTests(unittest.TestCase):
    def test_aliases_preserve_meaning_and_resolve_collisions(self):
        self.assertEqual(column_names(['Avg. score', 'Avg score', '2009', 'Completion %', '2nd', 'Rank']),
                         {'Avg. score':'avg_score', 'Avg score':'avg_score_2', '2009':'year_2009',
                          'Completion %':'completion_percent', '2nd':'second_place', 'Rank':'ranking'})

    def test_rename_preserves_physical_types_and_quoted_literal(self):
        row = dict(fixture='wiki-1', question='What was the Average Score for North School?',
                   mysql_schema='CREATE TABLE records ('
                   'Col LONGTEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin, '
                   f'{QUOTE}Average Score{QUOTE} DOUBLE, {QUOTE}North School{QUOTE} LONGTEXT);',
                   reference_sql=f"SELECT MAX({QUOTE}Average Score{QUOTE}) FROM records WHERE Col = 'North School'",
                   preview={'records':dict(columns=['Col','Average Score','North School'],total_rows=1)})
        result = renamed_record(row, 'school_scores')
        self.assertEqual(result['question'], 'What was the average_score for North School?')
        self.assertEqual(result['prompt_schema'],
                         'CREATE TABLE school_scores (col TEXT, average_score DOUBLE, north_school TEXT);')
        self.assertIn('LONGTEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin', result['mysql_schema'])
        self.assertEqual(result['preview']['school_scores']['columns'], ['col','average_score','north_school'])
        mysql = sqlglot.parse_one(result['reference_sql'],read='mysql')
        self.assertEqual([n.name for n in mysql.find_all(exp.Table)], ['school_scores'])
        self.assertEqual([n.this for n in mysql.find_all(exp.Literal)], ['North School'])

    def test_insert_payload_is_unchanged(self):
        values = "('O''Brien',2,NULL),('',3,'records')"
        insert = f'INSERT INTO {QUOTE}records{QUOTE} VALUES '+values
        self.assertEqual(list(renamed_inserts([insert], 'player_scores')),
                         [f'INSERT INTO {QUOTE}player_scores{QUOTE} VALUES '+values])
        with self.assertRaises(ValueError):
            list(renamed_inserts([f'INSERT INTO {QUOTE}records{QUOTE} (a) VALUES (1)'], 'player_scores'))


if __name__ == '__main__':
    unittest.main()
