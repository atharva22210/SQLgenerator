import unittest

from RL.preference_sql.contrast.build import check_families
from RL.preference_sql.localized.scale.build import family
from RL.preference_sql.localized.scale.select import balance, decision_direction
from RL.preference_sql.localized.scale.settings import lane_index


class LocalizedScaleTest(unittest.TestCase):
    def test_reference_families_have_two_distinguishing_fixtures(self):
        for skill in ('ranking','dates','predicates','joins','count_grain','grouping','where_having'):
            with self.subTest(skill=skill):
                rows = [row for pair in family('shop_style',skill,0) for row in pair]
                self.assertGreater(check_families(rows),0)
                self.assertEqual(len({lane_index(r['example_id'],4) for r in rows}),1)
                self.assertEqual(len({r['mysql_schema'] for r in rows}),1)

    def test_balance_caps_families_and_spreads_decisions(self):
        rows = [dict(example_id=f'{skill}-{domain}-{i}',family=skill,family_id=f'{skill}-{domain}',
                     style='shop_style',budget='zero',decision_direction='replace',sample_mode='free')
                for skill in ('dates','ranking') for domain in range(2) for i in range(10)]
        chosen = balance(rows,12)
        self.assertEqual(len(chosen),12)
        self.assertEqual(sum(r['family']=='ranking' for r in chosen),6)
        self.assertEqual(max(sum(r['family_id']==d for r in chosen) for d in {r['family_id'] for r in chosen}),3)
        self.assertEqual(chosen,balance(rows[::-1],12))

    def test_audit_detects_removing_an_unnecessary_clause(self):
        row = dict(chosen_sql='SELECT cost FROM sales ORDER BY cost',
                   rejected_sql='SELECT cost FROM sales ORDER BY cost LIMIT 5',decision_component='limit')
        self.assertEqual(decision_direction(row),'remove_limit')


if __name__=='__main__':
    unittest.main()
