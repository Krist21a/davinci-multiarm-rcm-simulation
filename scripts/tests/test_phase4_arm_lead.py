"""Side lead may not increase per-arm motion, alter the stimulus or bypass an alarm."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_arm_lead as study
from phase4_arm_lead import read,sha


class ArmLead(unittest.TestCase):
    def test_equal_waypoints(self):
        steady = study.travel('even')
        for name in study.MODES:
            grid = study.travel(name)
            self.assertEqual(grid.shape,(66,2))
            np.testing.assert_allclose(grid[11:60:12],steady[11:60:12],rtol=0.,atol=1.e-12)
            np.testing.assert_array_equal(grid[60:],np.full((6,2),1.5))
            if name!='pulse':
                np.testing.assert_allclose(grid.sum(1),steady.sum(1),rtol=0.,atol=1.e-12)
            delta = np.diff(grid,axis=0,prepend=np.zeros((1,2)))
            self.assertTrue(delta.min()>=-1.e-12 and delta.max()<=.05+1.e-12)
        np.testing.assert_array_equal(study.travel('left'),study.travel('right')[:,::-1])
        with self.assertRaises(ValueError):
            study.travel('unregistered')

    def test_censor_at_first_alarm(self):
        grid = study.travel('left')
        rows = [dict(step=i+1,mm=v.tolist(),alarms=['tear']) for i,v in enumerate(grid[:2])]
        with self.assertRaises(ValueError):
            study.metrics(rows,'left')
        with self.assertRaises(ValueError):
            study.lab.decode('0 0 1 2 3')

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'09cb91dba30264bf5b04e1057956721a2ff69c5d16429a012eab258f99a51af3')
        self.assertEqual(sha(root/'lock.json'),'43cca6f41451a1b0c5676e3752cf550318bd385119e61ad0956f773e956a6cdf')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['controls'],report['comparisons'],report['candidates']),(10,40,[]))
        self.assertEqual(report['reproduction']['matched'],98)
        self.assertFalse(report['authority'] or report['qualification'])
