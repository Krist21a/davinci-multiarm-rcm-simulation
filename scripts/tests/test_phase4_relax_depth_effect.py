"""Use a like-for-like ray/depth decomposition without manufacturing missing material rows."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_relax_depth_effect as exp


class DepthEffects(unittest.TestCase):
    def test_rays_only(self):
        before = np.tile([[.01,.0,.1],[.02,.0,.1]],(4,1,1))
        after = before.copy()
        after[:,0,0] += .001
        r = exp.attribution(before,after)
        self.assertAlmostEqual(r['mm'],1.)
        self.assertAlmostEqual(r['fixed_depth_mm'],1.)
        self.assertAlmostEqual(r['effects_mm']['outer_ray'],1.)
        self.assertAlmostEqual(r['fixed_ray_mm'],0.)

    def test_depth_only(self):
        before = np.tile([[.01,.0,.1],[.02,.0,.1]],(4,1,1))
        after = before.copy()
        after[:,1] *= 1.03
        r = exp.attribution(before,after)
        self.assertAlmostEqual(r['mm'],r['effects_mm']['inner_depth'])
        self.assertLess(r['mm'],0.)
        self.assertAlmostEqual(r['fixed_depth_mm'],0.)
        with self.assertRaisesRegex(ValueError,'correspondence'):
            exp.attribution(before[:2],after[:2])
        after[1,1,2] = 0.
        with self.assertRaisesRegex(ValueError,'correspondence'):
            exp.attribution(before,after)

    def test_locked_sensor_contradiction(self):
        p = exp.HOME/exp.ID
        self.assertEqual(exp.sha(p/'summary.json'),'2ae21a9dc084b6b29d6a934a9541c810fbcdac30b897fa85fcd861226cab2e95')
        # The full registration also checks raw images and predictions on external storage.
        # Validate the immutable local chain without making a normal unit test depend on F:.
        spec = exp.read(p/'start.json')
        self.assertEqual(spec['script'],exp.sha(Path(exp.__file__)))
        self.assertEqual(spec['parent'],exp.sha(exp.P/'summary.json'))
        self.assertEqual(spec['labels'],list(exp.LABELS))
        self.assertEqual(exp.read(exp.P/'summary.json')['lock'],exp.sha(exp.P/'lock.json'))
        self.assertEqual(exp.read(p/'lock.json')['start'],exp.sha(p/'start.json'))
        rows = exp.read(p/'scores.json')
        s = exp.read(p/'summary.json')
        self.assertEqual(s,dict(exp.summarize(rows),scores=exp.sha(p/'scores.json'),lock=exp.sha(p/'lock.json')))
        self.assertEqual((s['n'],s['measured'],s['reversed'],s['positive_with_reference_depth']),(12,9,2,2))
        self.assertFalse(s['authority'] or s['qualification'])
        for tag in ('waypoint_5','recovery_5'):
            r = rows['phase4_relax_probe_v8/probe_3_0'][tag]
            self.assertGreater(r['material']['mm'],1.6)
            self.assertLess(r['measured']['mm'],-.5)
            self.assertGreater(r['measured']['fixed_depth_mm'],1.5)
            self.assertAlmostEqual(sum(r['measured']['effects_mm'].values()),r['measured']['mm'])
