"""An overlapping pair of passive WORK exposures has no unmeasured transition step."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_sag_refresh as r
from phase4_sag_refresh import read, sha, trial


def row(error):
    return dict(compatible=True, ok=True, stage=dict(error_mm=error))


class Renewal(unittest.TestCase):
    def test_changeover_must_cover_both_estimates_and_all_steps(self):
        a = np.zeros(3)
        b = np.array([.04,0.,0.])
        path = np.linspace(a,2*b,16)
        good = r.window(path,a,b)
        self.assertEqual(r.audit(good,row(0.),row(abs(path[8,0]-.04))), (False,True))
        self.assertEqual(len(good['fixed_mm']),16)
        self.assertEqual(len(good['updated_mm']),8)
        self.assertEqual(good['change_mm'],.04)
        for tick in range(16):
            p = path.copy()
            p[tick] = [-.05,0.,0.]
            self.assertFalse(r.window(p,a,b)['passed'])
        for value in (-.02,.06):
            p = path.copy()
            p[8,0] = value
            self.assertFalse(r.window(p,a,b)['passed'])
        step = np.array([.05,0.,0.])
        fixed = r.window(np.tile(.5*step,(16,1)),a,step)
        self.assertLess(fixed['worst_mm'],.05)
        self.assertFalse(fixed['passed'])

    def test_no_replacement_or_shortening(self):
        a = np.zeros(3)
        p = np.zeros((16,3))
        self.assertFalse(r.window(p,None,a)['passed'])
        missing = r.window(p,a,None)
        self.assertEqual(r.audit(missing,row(0.),dict(compatible=False)), (True,False))
        missing['passed'] = True
        with self.assertRaises(ValueError):
            r.audit(missing,row(0.),dict(compatible=False))
        with self.assertRaises(ValueError):
            r.window(p[:15],a,a)
        p[8,0] = np.nan
        with self.assertRaises(ValueError):
            r.window(p,a,a)

    def test_layout_preserves_previous_study(self):
        saved = r.hold.OUT
        with r.layout():
            self.assertEqual(r.hold.OUT, r.OUT)
            self.assertEqual(trial.base.plan()['hold_ticks'],[30,38,46])
            self.assertEqual(trial.base.plan()['follow_ticks'],7)
            self.assertEqual(trial.base.plan()['n'], len(r.SLOTS))
        self.assertEqual(saved, r.hold.OUT)
        self.assertEqual(trial.base.plan()['hold_ticks'], [8,23,38])


if __name__ == '__main__':
    unittest.main()
