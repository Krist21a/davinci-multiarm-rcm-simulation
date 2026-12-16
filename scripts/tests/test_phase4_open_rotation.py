"""Rigid metric rotation keeps the original tip checks and refuses ambiguous geometry."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_open_rotation_replay as trial
from phase4_open_rotation_replay import eye,read,sha


class OpenRotation(unittest.TestCase):
    def test_rigid_pivot(self):
        source = eye.base.model.calibration()['rim']['blade']['profile']
        model = np.array(source)
        h,l,r,z = model.T
        for u,v in (([1,0,0],[0,1,0]),([0,1,0],[0,0,1])):
            curves = eye.rotate(model,[u,v])
            for k,x in enumerate([l,r,(l+r)/2]):
                orig = np.column_stack([x,h,z])
                np.testing.assert_allclose(curves[k]@curves[k].T,orig@orig.T,atol=1.e-12)
                np.testing.assert_allclose(curves[k]@np.cross(u,v),orig@np.cross(u,v),atol=1.e-12)
            np.testing.assert_allclose(curves[2],.5*(curves[0]+curves[1]),atol=1.e-12)
        with self.assertRaises(ValueError):
            eye.rotate(model,[[1,0,0],[1,0,0]])
        bad = model.copy()
        bad[0,1] = bad[0,2]
        with self.assertRaises(ValueError):
            eye.rotate(bad,np.eye(3)[:2])
        with self.assertRaises(ValueError):
            eye.project(curves,np.array([0.,0.,130.]),np.array([100.,1210.]))

    def test_ambiguity_and_no_fallback(self):
        for items in ([],[1,2]):
            with self.assertRaises(ValueError):
                eye.unique(items)
        self.assertEqual(eye.unique([3]),3)
        self.assertAlmostEqual(eye.HALF,.5*np.arctan2(.0015854031336883347,.010602241044864985))

    def test_locked_measurements(self):
        folder = trial.HOME/trial.ID
        report,lock,rows,plan = [read(folder/(n+'.json')) for n in ('summary','lock','scores','start')]
        self.assertEqual(sha(folder/'lock.json'),report['lock'])
        self.assertEqual(sha(folder/'scores.json'),report['scores'])
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(plan['angle_rad'],eye.HALF)
        self.assertEqual([(r['slot'],r['key']) for r in rows],
                         [(n,k) for n,keys in plan['slots'].items() for k in keys])
        for k,v in plan['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        for k,v in trial.summary(rows).items():
            self.assertEqual(report[k],v)
        self.assertFalse(report['qualification'] or report['authority'])
        for r in rows:
            if r['jaw']=='open' and r['observed']:
                selected = [name for name,fit in r['profiles'].items() if fit['valid']]
                self.assertEqual(selected,[r['mode']])
                fit = r['profiles'][selected[0]]
                self.assertLessEqual(max(fit['updates_mm']),.25)
                self.assertLess(max(fit['rms'][:2]),.60)
                self.assertLess(fit['rms'][2],.22)
        with self.assertRaises(ValueError):
            trial.summary(rows[:-1])
        for edit in (dict(ms=200.1),dict(negatives=0),dict(correct=False)):
            sample = deepcopy(rows)
            sample[0].update(edit)
            self.assertFalse(trial.summary(sample)['passed'])


if __name__=='__main__':
    unittest.main()
