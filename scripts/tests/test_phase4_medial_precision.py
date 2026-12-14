"""Postmortem calculations on synthetic observations only."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_medial_precision as diag
from phase4_plain_read import Datum


class Precision(unittest.TestCase):
    def test_training_only_receipt(self):
        path = ROOT/'validation/task/phase4_medial_precision_v1/report.json'
        self.assertEqual(diag.sha(path),'bf63c353740b8d1ea86eef8c206fdff4e55476e1b32c4de1044622692319d14c')
        report = diag.read(path)
        self.assertEqual(report['source'],diag.sha(Path(diag.__file__)))
        self.assertEqual(report['spec'],diag.sha(diag.SPEC))
        self.assertEqual(report['training'],diag.sha(diag.HOME/'train-summary.json'))
        self.assertTrue(report['posthoc'] and not report['qualification'] and not report['online'])
        pixels = report['pixels']
        self.assertEqual(pixels['reviews'],1920)
        self.assertEqual(pixels['frames_sharing'],1920)
        self.assertAlmostEqual(pixels['within_duplicate']/pixels['samples'],.12427641)
        self.assertEqual(list(report['matched']),diag.SHOTS[:-1])
        for key,comparison in report['matched'].items():
            self.assertEqual(comparison['same_rgb'],192)
            if key!=diag.SHOTS[0]:
                self.assertAlmostEqual(comparison['standardized_difference']['sd'],1.,delta=.03)
        self.assertEqual([row['guide_m'] for row in report['bands']],diag.BANDS)
        for b in report['bands']:
            for label in ('PARTIAL','FULL'):
                self.assertEqual(b[label]['signed_mm']['n'],48)
                self.assertGreater(b[label]['median_current_fraction'],.96)
        case, = report['refusals']
        self.assertEqual(case['key'],'family_013/probe_3_0')
        result = case['observed']
        self.assertAlmostEqual(result['current_mm']+result['baseline_mm'],result['difference_mm'])
        self.assertGreater(abs(result['current_mm']),.45)

    def test_duplicate_coordinates_in_both_columns(self):
        left = np.array([11,13,13]),np.array([2.,3.,-1.])
        right = np.array([11,12]),np.array([-2.,1.])
        rec = diag.covariance(left,right,.5)
        self.assertEqual(rec['shared'],1)
        self.assertEqual(rec['unique'],[2,2])
        self.assertEqual(rec['samples'],[3,2])
        np.testing.assert_array_equal(rec['cov_mm2'],[[2.,-1.],[-1.,1.25]])
        # A shared raw pixel with identical response cancels in a difference.
        cov = np.asarray(diag.covariance(left,left,.5)['cov_mm2'])
        np.testing.assert_array_equal(cov@[1.,-1.],np.zeros(2))

    def test_exact_signed_attribution(self):
        def frame(a,b,scale=1.):
            return dict(length_mm=[a,b],cov_mm2=scale*np.eye(2))
        base = frame(11.,11.)
        self.assertAlmostEqual(diag.propagate(base,frame(4.,4.1))['baseline_mm'],0.)
        self.assertAlmostEqual(diag.propagate(frame(11.,11.2),frame(4.,4.))['current_mm'],0.)
        observed = diag.propagate(frame(11.,11.2),frame(4.,3.6))
        expected = 13*(3.6/11.2-4/11)
        self.assertAlmostEqual(observed['difference_mm'],expected)
        self.assertAlmostEqual(observed['baseline_mm']+observed['current_mm'],expected)
        switched = diag.propagate(frame(11.2,11.),frame(3.6,4.))
        self.assertAlmostEqual(switched['difference_mm'],-expected)
        self.assertAlmostEqual(switched['conditional_sigma_mm'],observed['conditional_sigma_mm'])

    def test_depth_jacobian_matches_native_perturbation(self):
        axis = Datum(1147,1124,.504,54.,.133)
        u,d = np.meshgrid(np.arange(-22,-6),np.arange(360,-1,-1))
        ends = np.full(16,85)
        x,y = axis.pixels(u,d)
        z = .133-.000051*d+np.random.default_rng(14).normal(0,.0005,d.shape)
        good = np.ones_like(d,bool)
        def measure(depth):
            return diag.optics.bank(axis,u,d,ends,good,depth)
        ids,g = diag.projection(axis,x,y,u,d,ends,good,z,measure(z))
        unique,count = np.unique(ids,return_counts=True)
        self.assertGreater(count.max(),1)
        key = unique[count.argmax()]
        # One raw depth perturbation affects every sample mapped to this pixel.
        offset = 1.e-6*(2560*y+x==key)
        mm = (measure(z+offset)['length_mm']-measure(z-offset)['length_mm'])/.002
        self.assertAlmostEqual(mm,g[ids==key].sum(),places=8)
        with self.assertRaises(ValueError):
            diag.projection(axis,x,y,u,d,ends,good,z,dict(measure(z),samples=10000))


if __name__=='__main__':
    unittest.main()
