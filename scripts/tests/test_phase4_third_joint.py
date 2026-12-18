"""The third placement must remain within travel and orientation limits before any actuation."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_third_joint as study
from phase4_third_joint import fit,read,sha


class JointThird(unittest.TestCase):
    def test_travel_and_endpoint_share(self):
        x = np.array([.005,.1,.2])
        ray = np.array([.6,.8,0.])
        for length in (1.5,2.2,2.4):
            target = x+.001*length*ray
            a,b,trim = fit.distribute(x,target,.5)
            self.assertLessEqual(fit.distance(a,b),1.99800001)
            self.assertAlmostEqual(trim,min(.15,.5*max(0.,length-1.998)))
            np.testing.assert_allclose(b,target-.001*ray*trim)
            np.testing.assert_allclose(a-x,ray*max(0.,length-1.998-trim)*.001,atol=1.e-10)
        with self.assertRaises(ValueError):
            fit.distribute(x,x+.00261*ray,.5)
        with self.assertRaises(ValueError):
            fit.distribute(x,x+.0024*ray,0.)

    def test_measured_axes_and_contradiction(self):
        model = study.first.reach.constants()[0]
        ref = dict(axes=np.eye(3))
        u,v,_ = ref['axes']
        x,z = fit.direction(model,ref,[dict(u=u,v=v)]*2)
        line = -np.column_stack((x,np.cross(z,x),z))@model.blade_local()[0][0]
        self.assertGreater(min(-x@u,z@v,line@v/np.linalg.norm(line)),np.cos(np.deg2rad(5.)))
        with self.assertRaises(ValueError):
            fit.direction(model,ref,[dict(u=u,v=v),dict(u=-u,v=v)])

    def test_reject_missing_or_less_robust_mount(self):
        base = dict(passed=4,worst_start_mm=.25,both=1,displaced=3,by_mount=[1,0,0,0])
        gain = dict(base,worst_start_mm=.23,both=2,displaced=5,by_mount=[1,1,0,0])
        self.assertTrue(study.eligible(gain,base,4))
        for loss in (dict(passed=3),dict(worst_start_mm=.27),dict(by_mount=[0,1,1,0])):
            self.assertFalse(study.eligible(dict(gain,**loss),base,4))
        with self.assertRaisesRegex(ValueError,'missing slot'):
            study.summarize({})

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'3579cc4873831bf05083035324a545bbcd8c7d3bc4d6bfa41d11fcfd9066cc9f')
        self.assertEqual(sha(root/'lock.json'),'be2d8e9b8af8ee1ca02b95652a584b5806103436ad4f3698d95eba20f46c9205')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['slots'],report['available']),(52,43))
        self.assertEqual(report['eligible'],['direction'])
        self.assertEqual(report['stats']['direction']['both'],32)
        self.assertEqual(report['stats']['registered']['both'],10)
        self.assertFalse(report['authority'] or report['qualification'])
