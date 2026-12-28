import csv
import shutil
import sqlite3
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from RL.data_preparation.final_execution_launch import fixture_evidence
from RL.external_source_profile.business_pilot.sources import NAMES
from RL.external_source_profile.finch.freeze import schedule
from RL.external_source_profile.finch.stage import convert, fixture, table_metadata


class FinchExtensionTests(unittest.TestCase):
    def test_sqlite_text_literals_and_identifier_renaming(self):
        with sqlite3.connect(':memory:') as db:
            db.execute('CREATE TABLE "Sale Items" ("AccountName" TEXT, "Amount" REAL)')
            db.execute('INSERT INTO "Sale Items" VALUES (?, ?)', ('west zone', 3.25))
            query = 'SELECT Amount FROM "Sale Items" WHERE AccountName = "west zone"'
            self.assertEqual(db.execute(query).fetchall(), [(3.25,)])
            _, mysql, scopes = convert({'SQL': query}, table_metadata(db))
            self.assertIn("FROM `sale_items`", mysql)
            self.assertIn("`account_name` = 'west zone'", mysql)
            self.assertEqual(set(scopes), {'sale items'})

    def test_typed_fixture_preserves_empty_values_and_content_address(self):
        with TemporaryDirectory() as temp, sqlite3.connect(':memory:') as db:
            root = Path(temp)
            db.execute('CREATE TABLE customers (id INT, note TEXT)')
            db.executemany('INSERT INTO customers VALUES (?,?)', [(1,None), (2,''), (3,'NULL')])
            schema = table_metadata(db)
            fixture(db, {'customers': schema['customers'][1]}, schema, root, 'scope')
            source = root/'fixtures'/'scope'
            with (source/'customers.csv').open() as stream:
                self.assertEqual(list(csv.reader(stream)),
                                 [['id','note'], ['1','null'], ['2','""'], ['3','"NULL"']])
            target = root/'second'
            shutil.copytree(source, target)
            row = dict(mysql_schema='CREATE TABLE customers (id INT, note TEXT);',
                       reference_sql='SELECT note FROM customers',
                       fixture_csv_encoding='json_cells_v1', fixture_directory=str(source))
            evidence = fixture_evidence(row, {}, approved_root=root)
            second = fixture_evidence(dict(row, fixture_directory=str(target)), {}, approved_root=root)
            self.assertTrue(evidence['adequate_populated_fixture'])
            self.assertEqual(evidence['fixture_table_rows'], {'customers': 3})
            self.assertEqual(evidence['source_fixture_sha256'], second['source_fixture_sha256'])

    def test_balanced_cycle_accounts_for_replacement(self):
        sizes = dict(zip((*NAMES, 'finch'), (1200, 281, 410), strict=True))
        rows = [dict(source=source, example_id=f'{source}:{i}') for source,n in sizes.items() for i in range(n)]
        manifest = schedule(rows)
        ids = manifest['nominal_cycle_prompt_ids']
        self.assertEqual(len(ids), 2000)
        for offset in range(0, 2000, 5):
            self.assertEqual(Counter(i.split(':')[0] for i in ids[offset:offset+5]),
                             {NAMES[0]:3, NAMES[1]:1, 'finch':1})
        self.assertEqual(manifest['sources'][NAMES[1]]['repeat_draws'], 119)
        self.assertEqual(manifest['sources']['finch']['repeat_draws'], 0)


if __name__ == '__main__':
    unittest.main()
