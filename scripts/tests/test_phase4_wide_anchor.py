"""Independent patch pixels, native strip rejection limits and frozen paired denominators."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_wide_anchor_replay as trial
from phase4_wide_anchor_replay import sensor,sha,read


class BankPatch(unittest.TestCase):
    def setUp(self):
        self.u,self.d = np.meshgrid(np.arange(-6,6)+.5,np.arange(14.)+.1)
        self.z = 135.-.4*self.d
        self.stock = self.d<10.
        self.top = (self.u>=0.)&(self.u<2.)&self.stock
        self.wall = (self.u>=0.)&(self.u<2.)&~self.stock

    def fit(self):
        return sensor.anchored(self.d,self.z,self.top,self.wall,10.,135.,self.u,self.stock)

    def test_independent_rays_and_native_noise(self):
        def profile(d,z,top,wall,lip,z0):
            self.assertEqual(top.sum()-self.top.sum(),12)
            self.assertTrue((self.u[top]>=0.).all())
            self.assertTrue(np.array_equal(wall,self.wall))
            return -4.,.1,np.where(np.r_[self.top[top],np.ones(wall.sum(),bool)],
                                  np.tile([-.4,.4],20),0.)
        with patch.object(sensor.prior,'curve',profile):
            result = self.fit()
            self.assertEqual(len(result[-1]),28)
            self.assertTrue((abs(result[-1])==.4).all())
        with patch.object(sensor.prior,'curve',return_value=(-4.,.1,np.zeros(40))):
            with self.assertRaises(sensor.Unreadable):
                self.fit()

    def test_no_substitution_of_bad_patch(self):
        for missing in ('color','depth'):
            self.setUp()
            if missing=='color':
                self.stock[2,9] = False
            else:
                self.z[2,9] = 0.
            with patch.object(sensor.prior,'curve',side_effect=AssertionError('bad ray used')):
                with self.assertRaises(sensor.Unreadable):
                    self.fit()

    def test_original_comparison_and_negative_controls(self):
        folder = ROOT/'validation/task'/trial.ID
        plan,lock,scores,summary = [read(folder/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(folder/'summary.json'),'d251226a55ead354b8943ed1c09179afb38182f5f3a288f3dce66511eef7d5c1')
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(folder/'lock.json'),summary['lock'])
        self.assertEqual(sha(folder/'scores.json'),summary['scores'])
        self.assertEqual(len(lock['files']),12)
        self.assertEqual(plan['previous'],trial.PIN)
        for k,v in plan['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        earlier = read(trial.HOME/'scores.json')
        pairs = trial.against(earlier['poses']+earlier['triplets'])
        for key in scores:
            for row,prior in zip(scores[key],earlier[key],strict=True):
                self.assertEqual(row,pairs(row,prior,prior['expected']))
                self.assertEqual(row['previous'],prior['surface'])
                self.assertEqual(row['adverse']['surface'],'UNKNOWN')
        for k,v in trial.summarize(scores).items():
            self.assertEqual(v,summary[k],k)
        self.assertFalse(summary['passed'] or summary['authority'] or summary['qualification'])
        for key,expected in [('stations',[167,2,6,0,180]),('triplets',[37,1,3,0,40])]:
            self.assertEqual([summary[key][k] for k in ('correct','gained','lost','errors','adverse')],expected)
        for key in scores:
            self.assertTrue(all(r['correct'] for r,old in zip(scores[key],earlier[key]) if old['lost']))
        with self.assertRaises(ValueError):
            trial.against([scores['poses'][0]]*220)


if __name__=='__main__':
    unittest.main()
