"""CSV percent identifiers and supplied-fixture adequacy protect execution rewards."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from RL.data_preparation.execution import csv_insert_template


class FinalExecutionTests(unittest.TestCase):
    def test_percent_identifiers_are_driver_escaped_not_renamed(self):
        template=csv_insert_template('table%',['growth%','strange`column'])
        self.assertEqual(template % ('1','2'),
            'INSERT INTO `table%` (`growth%`,`strange``column`) VALUES (1,2)')

    def test_fixture_evidence_requires_each_referenced_table_populated(self):
        from RL.data_preparation import final_execution_launch as launch
        with tempfile.TemporaryDirectory() as folder,patch.object(launch,'ROOT',Path(folder)):
            Path(folder,'a.csv').write_text('id\n1\n2\n')
            Path(folder,'b.csv').write_text('id\n')
            row=dict(mysql_schema='CREATE TABLE a(id INT); CREATE TABLE b(id INT);',
                reference_sql='SELECT a.id FROM a JOIN b ON a.id=b.id',fixture_directory=folder)
            evidence=launch.fixture_evidence(row,{})
            self.assertEqual(evidence['fixture_table_rows'],{'a':2,'b':0})
            self.assertFalse(evidence['adequate_populated_fixture'])
            old=evidence['source_fixture_sha256']
            Path(folder,'b.csv').write_text('id\n1\n')
            populated=launch.fixture_evidence(row,{})
            self.assertTrue(populated['adequate_populated_fixture'])
            self.assertNotEqual(old,populated['source_fixture_sha256'])

    def test_fixture_evidence_ignores_unreferenced_empty_table(self):
        from RL.data_preparation import final_execution_launch as launch
        row=dict(mysql_schema='CREATE TABLE a(id INT); CREATE TABLE b(id INT);',
            reference_sql='WITH c AS (SELECT id FROM a) SELECT id FROM c',
            fixture_inserts=['INSERT INTO a VALUES (1),(2)'])
        evidence=launch.fixture_evidence(row,{})
        self.assertTrue(evidence['adequate_populated_fixture'])
        self.assertEqual(evidence['referenced_base_tables'],['a'])


if __name__=='__main__':unittest.main()
