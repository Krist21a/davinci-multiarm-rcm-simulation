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


if __name__ == '__main__':
    unittest.main()
