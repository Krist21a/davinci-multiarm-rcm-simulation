"""Reconcile the projected calibration receipt with the training fit and physical denominator."""
from collections import Counter
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import run_phase4_projected_batch as batch

PLAN = batch.development.PLAN
TRAIN = PLAN.parent/'train-summary.json'
RECEIPT = PLAN.parent/'calibration-summary.json'


class ProjectedCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = batch.read(RECEIPT)

    def test_locked_calibration_with_unchanged_training_weights(self):
        s = self.result
        self.assertEqual(batch.sha(RECEIPT),'2a2e756cf07046efa81419b5f8bf56b39d9864c6ca82c24c3b9baf440f59c7cb')
        self.assertEqual(s['predictions'],'eb1a59d67735929f397c58ae103aa5d38b17fe2befa81f10b20b2360bb091acd')
        self.assertEqual(s['scoring'],'1ede09e7595757b171f0c557a090edbb392ae50a5bbe42a296b36a3898677fe8')
        self.assertEqual(s['acquisition'],'a1d5622cacf9658a8a7f09e623f190e61878c147a7a0267c45bd2bf18546fe16')
        self.assertTrue(batch.gate(s,'calibration',batch.sha(PLAN)))
        self.assertFalse(s['qualification'] or s['online'])
        self.assertEqual(s['model'],batch.sha(TRAIN))
        self.assertEqual(s['models'],batch.read(TRAIN)['models'])
        self.assertEqual(s['selection']['line'],batch.read(TRAIN)['line'])
        self.assertEqual(s['guide_order'],[.0005,.0001,.0015,None])

    def test_grip_is_measured_throughout_each_pair(self):
        m = self.result['mechanical']
        self.assertEqual((m['families'],m['pairs'],m['episodes']),(16,64,128))
        self.assertEqual(m['support_steps'],128*672)
        self.assertEqual(m['wall_calls'],640)
        self.assertEqual(m['wall_correct'],640)
        self.assertLessEqual(m['worst_review_ms'],200.)
        for arm in ('psm1','psm3'):
            self.assertGreaterEqual(m['minima']['retained'][arm],3)
            self.assertGreaterEqual(m['minima']['min_deep_nodes'][arm],1)
            self.assertGreaterEqual(m['minima']['min_deepest_mm'][arm],2.5)

    def test_both_candidates_share_all_histories_with_no_false_clear(self):
        expected = {f'family_{i:03d}/probe_{j}_{k}' for i in range(48,64)
                    for j in range(4) for k in range(2)}
        choices = self.result['candidates']
        self.assertEqual(set(choices),{'current','previous_current'})
        for name,choice in choices.items():
            summary = choice['summary']
            self.assertTrue(summary['passed'])
            self.assertEqual(choice['selection']['variant'],name)
            rows = summary['cases']
            self.assertEqual(len(rows),128)
            self.assertEqual({x['key'] for x in rows},expected)
            counts = Counter((x['band'],x['actual']) for x in rows)
            self.assertEqual(counts,{(b,k):16 for b in range(4) for k in ('PARTIAL','FULL')})
            for row in rows:
                self.assertTrue(row['matched'] and row['history'])
                self.assertEqual(row['calls'],5)
                self.assertLessEqual(row['worst_ms'],200.)
                full = row['actual']=='FULL'
                self.assertEqual(row['head'],'clean' if full else 'partial')
                self.assertEqual(row['candidate'],full)
                self.assertEqual(row['terminal'],'TARGET_CANDIDATE' if full else 'UNKNOWN')
        self.assertGreater(choices['previous_current']['margin'],choices['current']['margin'])
        self.assertEqual(self.result['selection'],choices['previous_current']['selection'])


if __name__=='__main__':
    unittest.main()
