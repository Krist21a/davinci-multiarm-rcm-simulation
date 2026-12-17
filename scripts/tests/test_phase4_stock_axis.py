"""Test edge-frame covariance, handedness, training contributions and family separation."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_stock_axis as study
from phase4_stock_axis import read,sha,HOME,ID,vision


class StockAxisTest(unittest.TestCase):
    def test_basis(self):
        p = np.array([.010,.020,.150])
        shift = np.array([0.,-8.,0.])
        axes = np.array([[0,1,0],[-1,0,0],[0,0,1]])
        np.testing.assert_allclose(vision.diagonal(p,axes,shift),[.018,.020,.150])
        with self.assertRaises(ValueError):
            vision.diagonal(p,-axes,shift)
        with self.assertRaises(ValueError):
            vision.diagonal(p,axes,shift*np.nan)
        with self.assertRaises(ValueError):
            vision.basis(np.zeros((1440,1920,3),np.uint8),np.zeros((1440,1920)),np.zeros((1440,1920),bool))

    def test_leave_one_family_out(self):
        rows = {f'family_{i:03d}':np.zeros((8,3,3)).tolist() for i in range(48)}
        for m in rows['family_000']:
            m[0][2] = 1.
        grade = study.summarize(rows)['leave_one_family_out'][0]
        self.assertEqual(grade['maximum_mm'],1.)
        self.assertEqual(grade['below_005'],47*8)
        rows['family_000'].pop()
        with self.assertRaises(ValueError):
            study.summarize(rows)

    def test_training(self):
        folder = HOME/ID
        plan,rows,report = [read(folder/(k+'.json')) for k in ('start','scores','summary')]
        self.assertEqual(sha(folder/'summary.json'),'60fcb61c3956f4b3fee0c634244c9d00debe20f6a3064a8fe11008e30426585d')
        for f,digest in plan['files'].items():
            self.assertEqual(sha(ROOT/f),digest,f)
        self.assertEqual(report,dict(study.summarize(rows),start=sha(folder/'start.json'),
                                     scores=sha(folder/'scores.json')))
        self.assertEqual(list(rows),list(plan['family_pins']))
        self.assertEqual(report['frames'],384)
        self.assertEqual([d['below_005'] for d in report['leave_one_family_out']],[21,70,70])
        self.assertFalse(report['authority'] or report['qualification'])


if __name__=='__main__':
    unittest.main()
