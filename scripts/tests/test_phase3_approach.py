"""Closed approach studies and immutable selection of shared camera settings."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis', 'vision')]
import run_phase3_approach as approach
import run_phase3_pairs as pairs
from run_phase3_approach import base, optics


class ApproachTests(unittest.TestCase):
    def screen(self, name):
        directory = ROOT/'validation/task'/name
        data = base.load(directory/'summary.json')
        reg = base.load(optics.verify(directory/'registration.json', data['registration_sha256']))
        for path, pin in reg['sources'].items():
            self.assertEqual(base.sha256(ROOT/path), pin, path)
        self.assertEqual(reg['plan']['tolerance_mm'], .0125)
        rows = data['cases']+data.get('feedback', [])
        passing = []
        for choices in zip(*(row['candidates'] for row in rows), strict=True):
            pose = [choices[0]['angle_deg'], choices[0]['fraction']]
            for item in choices:
                self.assertEqual([item['angle_deg'], item['fraction']], pose)
                if item['exact']:
                    self.assertTrue(item['nominal'] and item['alignment']['admissible'])
                    self.assertNotIn('first_failure', item)
                    self.assertLessEqual(item['advance_mm'], 2.000000001)
                    self.assertEqual(item['predicted']['off_centre'], [])
                    self.assertEqual(item['predicted']['lost'], 2*(reg['plan']['prefix']+2))
            if all(item['exact'] for item in choices):
                passing.append(pose)
        self.assertEqual(passing, data['passing'])
        self.assertEqual(passing[0] if passing else None, data['selected'])
        return data

    def test_unmodified_third_fails_both_case_requirement(self):
        data = self.screen('phase3_reserve_third_v1')
        self.assertFalse(data['passing'])
        self.assertEqual([sum(c['exact'] for c in r['candidates']) for r in data['cases']], [24, 0])

    def test_closed_waypoint_rehearsal_is_not_a_completed_trial(self):
        name = 'phase3_approach_five_v1'
        doc = base.load(ROOT/'validation/task'/name/'summary.json')
        self.assertEqual((doc['confirmed'], doc['verified']), (2, 0))
        self.assertEqual(doc['protocol']['approach_mm'], {'5': .8})
        self.assertTrue(all(c['reason'] == 'third closure inhibited' for c in doc['cases']))
        self.assertTrue(all(c['progress'] == [0, 3, 5] for c in doc['cases']))
        self.assertEqual(base.sha256(Path(approach.__file__)), doc['sources']['scripts/task/run_phase3_approach.py'])

    def test_paired_protocol_uses_first_shared_setting(self):
        data = self.screen('phase3_reserve_third_v2')
        spec = base.load(ROOT/'config/task/phase3_approach_seven_v1.json')
        self.assertEqual(spec['modes'], ['fixed', 'feedback'])
        self.assertEqual(spec['closures'], 3)
        self.assertEqual(base.sha256(Path(pairs.__file__)), spec['launcher_sha256'])
        slot = spec['screens']['5']
        self.assertEqual(base.load(optics.verify(ROOT/slot['summary'], slot['sha256'])), data)
        self.assertEqual(len(data['passing']), 19)
        self.assertEqual(data['selected'], [4.75, .3])

    def test_native_damage_stops_and_optical_refusals_remain_separate(self):
        doc = base.load(ROOT/'validation/task/phase3_approach_seven_v1/summary.json')
        self.assertEqual(len(doc['cases']), 4)
        self.assertEqual(doc['confirmed'], 0)
        self.assertTrue(all(p['matched'] and p['triggers'] == 9 for p in doc['pairs']))
        for case in doc['cases']:
            self.assertFalse(case['gates']['withdrawal'] or case['gates']['release'])
            self.assertEqual(case['support']['steps'], 546)
            if case['mode'] == 'fixed':
                self.assertEqual(case['progress'], [0, 3, 5, None])
                self.assertTrue(case['events'][-1]['exact'])
                self.assertFalse(case['off_centre'])
            else:
                self.assertEqual(case['progress'], [0, 3, 5])
                self.assertFalse(case['events'][-1]['exact'])
                self.assertEqual(sorted(case['off_centre']), [[10, 11], [11, 34], [11, 35]])
        self.assertFalse(self.screen('phase3_reserve_third_v3')['passing'])

    def test_seven_row_fit_keeps_held_out_limit_and_rejects_corruption(self):
        root = ROOT/'validation/task/phase3_wall_crease_v1'
        doc = base.load(root/'summary.json')
        plan = base.load(optics.verify(root/'registration.json', doc['registration_sha256']))
        for key, value in plan['sources'].items():
            self.assertEqual(base.sha256(ROOT/key), value)
        self.assertTrue(doc['passed'])
        self.assertEqual(sum(x['accepted'] for x in doc['trials']), 2)
        for row in doc['trials']:
            self.assertEqual(row['accepted'], row['expected'])
            if row['accepted']:
                self.assertEqual(row['states'], ['OPEN']*7+['INTACT']*2)
                self.assertEqual(len(row['tests']), 4)
                self.assertTrue(all(row['tests'].values()))
                bank = row['last']['inward'][1]
                self.assertGreater(bank['planar_p95_mm'], .10)
                self.assertLessEqual(bank['error_p95_mm'], .10)

    def test_negative_rate_ceiling_preserves_prior_vetoes_and_smaller_limits(self):
        import run_phase3_controlled as control
        support = dict(psm1=[0, 1, 2], psm3=[3, 4, 5])
        self.assertEqual(control.bounded(.025, .01, False, support, -.03), .002)
        self.assertEqual(control.bounded(.025, .01, False, support, .03), .025)
        self.assertEqual(control.bounded(.001, .001, False, support, -.03), .001)
        with self.assertRaises(ValueError):
            control.bounded(.025, .01, False, support, float('nan'))

    def test_capped_feedback_preserves_support_through_seven_rows(self):
        item = base.load(ROOT/'validation/task/phase3_controlled_seven_v1/summary.json')
        self.assertEqual((item['confirmed'], item['verified']), (4, 0))
        self.assertTrue(all(pair['matched'] and pair['triggers'] == 10 for pair in item['pairs']))
        for path, pin in item['sources'].items():
            self.assertEqual(base.sha256(ROOT/path), pin)
        for row in item['cases']:
            feedback = row['mode'] == 'feedback'
            self.assertEqual(row['progress'], [0, 3, 5, 7])
            self.assertEqual(row['final']['newly_dead_edges'], 14)
            self.assertTrue(all(r['exact'] for r in row['events']))
            self.assertEqual(row['support']['steps'], 619)
            self.assertAlmostEqual(row['support']['end_pull_mm'], .18 if feedback else .20)
            self.assertEqual(row['reason'], 'fourth closure inhibited')
            self.assertTrue(row['gates']['isolation'] and row['gates']['optical_limit'])
            self.assertFalse(row['gates']['withdrawal'] or row['gates']['release'])


if __name__ == '__main__':
    unittest.main()
