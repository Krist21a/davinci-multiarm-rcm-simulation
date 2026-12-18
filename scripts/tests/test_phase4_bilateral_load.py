"""The diagnostic may vary preload but not retain extra poses after alarms."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_bilateral_load as study
from phase4_bilateral_load import read,sha


class BilateralLoad(unittest.TestCase):
    def test_matched_waypoints(self):
        world = SimpleNamespace(tcp=np.zeros((8,2,3,4)),u=np.array([1.,0.,0.]))
        baseline = study.schedule(world,'equal')
        for k,v in study.MODES.items():
            grid = study.schedule(world,k)
            self.assertEqual(grid.shape,(419,2,3,4))
            np.testing.assert_array_equal(grid[:7],baseline[:7])
            np.testing.assert_allclose(1000.*grid[7,:,0,3],(np.array(v)-.2)*[-1,1],atol=1.e-10)
            np.testing.assert_array_equal(grid[7],grid[352])
            np.testing.assert_allclose(1000.*(grid[-1,:,0,3]-grid[352,:,0,3]),[1.5,-1.5],atol=1.e-10)
            np.testing.assert_array_equal(grid[-1],grid[-7])
        with self.assertRaises(ValueError):
            study.schedule(world,'unknown')

    def test_first_alarm_is_final(self):
        bad = [dict(step=1,alarms=['tear']),dict(step=2,alarms=['tear'])]
        with self.assertRaises(ValueError):
            study.grade(bad)
        with self.assertRaises(ValueError):
            study.grade([dict(step=1,alarms=[])])

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'d7795815e31dc72262031d500eff6d4fa7a0bdd238a03855a011d96541cd59f1')
        self.assertEqual(sha(root/'lock.json'),'65f095045d625de56e6b9b34df50e30c9a1bd8d31ea30b0efc8dd436cf29fd94')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['controls'],report['comparisons']),(5,32))
        self.assertEqual(report['candidates'],[])
