"""No stale frame, invalid blade, crossed plateau or unavailable stage may produce a pass."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/analysis'))
import phase4_sag_forecast as movement
from phase4_sag_forecast import read, sha


def sample(name, distance):
    point = [distance, .008, .125]
    tip = [0., 0., .125]
    axes = np.eye(3).tolist()
    landmark = dict(prefix=0, cross_checked=False, point_m=point, displacement_m=[distance,.008,0.])
    obs = dict(digest=name, bound=True, jaw='closed', mode='measured', tip_m=tip, uncut_hypothesis=True,
               chart=dict(axes=axes, tip_m=tip), landmark=landmark)
    def sensor(value):
        call = dict(bound=True, late=False, ms=70., reader_ms=66., observation=value, agreement=False)
        return dict(issue=None, ms=70., call=call)
    photo = dict(sha256=name, digest=name, blade=sensor(obs),
                 edge=sensor(dict(bound=True, digest=name, axes=axes)))
    estimate = dict(sha256=name, compatible=True, issue=None, joints=[0.]*6, optical=dict(ok=True))
    return photo, estimate


class Pair(unittest.TestCase):
    def test_two_visible_points_only(self):
        before, after = sample('a', .00001), sample('b', .00007)
        original = deepcopy((before, after))
        np.testing.assert_allclose(movement.correction(before, after, .75), [.03,0.,0.])
        np.testing.assert_allclose(movement.correction(after, before, .75), [-.03,0.,0.])
        self.assertEqual((before, after), original)
        self.assertEqual(movement.PAIRS, [(0,1),(1,2),(3,4),(4,5),(6,7),(7,8)])

    def test_ineligible_pair_never_reaches_solver(self):
        before = sample('a', 0.)
        for after, gap in [(before,.75), (sample('b', .0001), .75), (sample('b', 0.), .70),
                           (sample('b', 0.), -.75), (sample('b', float('nan')), .75)]:
            result = movement.forecast(None, before, after, gap, None)
            self.assertFalse(result['compatible'])
            self.assertNotIn('forecast', result)
        for change in ('blade','edge','moving','mixed','late','missing','axes','agreement','reuse'):
            photo, pose = sample('b', .00002)
            if change in ('blade','edge'):
                photo[change]['issue'] = 'unavailable'
            elif change == 'moving':
                pose['joints'][0] += .001
            elif change == 'mixed':
                pose['sha256'] = 'other'
            elif change == 'late':
                photo['edge']['call']['late'] = True
            elif change == 'missing':
                pose['compatible'] = False
            elif change == 'axes':
                photo['edge']['call']['observation']['axes'] = np.diag([-1.,-1.,1.]).tolist()
            elif change == 'agreement':
                photo['blade']['call']['agreement'] = True
            else:
                photo['digest'] = 'a'
            with self.assertRaises(ValueError, msg=change):
                movement.correction(before, (photo,pose), .75)
            with self.assertRaises(ValueError, msg=change):
                movement.correction((photo,pose), before, .75)


class Replay(unittest.TestCase):
    def setUp(self):
        root = movement.HOME
        self.rows = read(root/'scores.json')
        self.report = read(root/'summary.json')

    def test_pins_and_denominators(self):
        root = movement.HOME
        self.assertEqual(sha(root/'summary.json'), '77416ae7ae8ba83d3e65ebffec87f2aa227fef5246babb7bd8e6a9d01ff1559d')
        self.assertEqual(sha(root/'scores.json'), self.report['scores'])
        self.assertEqual(sha(root/'lock.json'), self.report['lock'])
        lock = read(root/'lock.json')
        self.assertEqual(list(lock['files']), movement.SLOTS)
        self.assertEqual(sha(root/'start.json'), lock['start'])
        start = read(root/'start.json')
        self.assertEqual(start['protocol'], read(movement.SPEC))
        self.assertEqual(sha(movement.SPEC), movement.PIN)
        for name, pin in start['sources'].items():
            self.assertEqual(sha(ROOT/name), pin, name)
        old = movement.trial.HOME/'estimates'
        self.assertEqual(sha(old/'summary.json'), self.report['parent'])
        baseline = read(old/'scores.json')
        for row in self.rows:
            group = baseline[row['slot']]['rows']
            a,b = [next(r for r in group if r['key'] == row[k]) for k in ('previous','key')]
            self.assertEqual([a['sha256'],b['sha256']], row['images'])
            self.assertEqual((a['index'], b['index']), (row['index'], row['index']))
            self.assertAlmostEqual(row['interval_s'], .75)
            self.assertEqual(b['timing']['worst_mm'], row['before_mm'])
            self.assertEqual(row['before'], b['ok'] and b['timing']['passed'])
            self.assertEqual(row['timing']['local_mm'], b['timing']['local_mm'])
            self.assertEqual(a['ok'] and b['ok'], row['original_ok'])
        result = movement.summarize(self.rows)
        self.assertTrue(all(self.report[k] == v for k,v in result.items()))
        self.assertFalse(result['passed'] or self.report['closure_authority'] or self.report['online']
                         or self.report['new_families'] or self.report['proposed_stage_executed'])
        for item in result['windows'].values():
            self.assertEqual([item[k] for k in ('n','valid','fixed','held','gained','lost')], [6,6,4,5,2,1])
        self.assertEqual([row['timing']['first_violation_tick'] for row in self.rows
                          if not row['timing']['passed']], [0,0])

    def test_window_omissions_and_intermediate_errors(self):
        for data in [self.rows[:-1], self.rows[::-1], self.rows[:1]+self.rows[:-1]]:
            with self.assertRaises(ValueError):
                movement.summarize(data)
        self.rows[0]['timing']['errors_mm'][7] = .05
        with self.assertRaises(ValueError):
            movement.summarize(self.rows)
        self.rows[0]['timing'].update(worst_mm=.05, passed=False)
        self.assertEqual(movement.summarize(self.rows)['windows']['23']['held'],4)
        self.rows[0].update(compatible=False, stage=dict(ok=False), timing=dict(passed=False))
        group = movement.summarize(self.rows)['windows']['23']
        self.assertEqual((group['valid'], group['held'], group['lost']), (5,4,2))


if __name__ == '__main__':
    unittest.main()
