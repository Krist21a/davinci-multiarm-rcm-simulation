"""The raw centre, optical surface and both independent depth fits must agree."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','vision','learn','tests')]
import phase4_hold_native_depth as study
from phase4_hold_native_depth import optical,sha,read


class InnerDepth(unittest.TestCase):
    def setUp(self):
        self.rgb = np.tile(np.uint8([219,107,122]),(41,41,1))
        self.z = np.full((41,41),.13)
        self.valid = np.ones((41,41),bool)
        self.packet = self.rgb,self.z,self.valid
        self.k = np.array([900.,900.,10.,10.])

    def read_depth(self,xy=(10.,10.)):
        return optical.measure(self.packet,xy,self.k,3.2,(20,20))

    def test_disjoint_and_held_out(self):
        with patch.object(optical,'station_depth',wraps=optical.station_depth) as fit:
            form = self.read_depth()
        np.testing.assert_allclose(form['xyz'],[0.,0.,.13],atol=1.e-12)
        a,b = (set(map(tuple,c.args[0])) for c in fit.call_args_list)
        self.assertFalse(a & b)
        self.assertNotIn((0.,0.),a|b)
        self.assertEqual(len(a|b),form['pixels'])
        self.assertIsNone(self.read_depth((18.,10.)))

    def test_centre_veto_and_inconsistent_planes(self):
        self.z[20,20] = .134
        self.assertIsNone(self.read_depth())
        self.z[20,20] = .13
        y,x = np.mgrid[:41,:41]
        self.z[(x+y)%2==1] += .001
        self.assertIsNone(self.read_depth())

    def test_occlusion_missing_ray_and_incomplete_surface(self):
        self.rgb[20,20] = [80,80,80]
        self.assertIsNone(self.read_depth())
        self.rgb[20,20] = self.rgb[19,20]
        self.valid[20,21] = False
        self.assertIsNone(self.read_depth())
        self.valid[20,21] = True
        self.z[21,20] = np.nan
        self.assertIsNone(self.read_depth())
        self.assertIsNone(self.read_depth(None))

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'0c9d84e5fc20cffd04dc66f1d06a75a98f6aa12daff1de4d794a96c1dfd043e9')
        self.assertEqual(sha(root/'lock.json'),'a4fddbbe8b605ffd62881b19965fd5d590ae222733d18d85e71655a984312fc2')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertTrue(report['passed'])
        self.assertEqual(report['groups']['missing']['frames'],1)
        self.assertEqual(report['groups']['withheld']['tests'],828)
        self.assertEqual(report['groups']['withheld']['incorrect'],0)
        self.assertFalse(report['authority'] or report['qualification'])
