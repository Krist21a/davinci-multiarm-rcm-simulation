"""Assess only first-bite optical landmarks and retain incomplete trajectories."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_second_landmark as study
from phase4_second_landmark import read,sha,HOME,ID


class LandmarkTest(unittest.TestCase):
    def test_no_invention(self):
        chart = dict(observed=True,remaining_mm=8.65,front_m=[.0,.0,.14],tip_m=[0.,-.006,.14],
                     correction_m=[.00001,0.,0.],v=[0.,1.,0.])
        def sample(value):
            return dict(bound=True,jaw='closed',chart=value,landmark=study.eye.work.chart.landmark(value))
        item = sample(chart)
        np.testing.assert_allclose(study.target(item),[.00001,.0012975,.14])
        self.assertIsNone(study.target(dict(item,bound=False)))
        self.assertIsNone(study.target(dict(item,jaw='open')))
        self.assertIsNone(study.target(dict(item,landmark=None)))
        self.assertIsNone(study.target(sample(dict(chart,remaining_mm=11.245))))
        item['landmark']['point_m'][0] += .0001
        with self.assertRaises(ValueError):
            study.target(item)

    def test_no_qualification(self):
        folder = HOME/ID
        plan,lock,rows,report = [read(folder/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(folder/'summary.json'),'bc7ace99c16102e5f1937ca401907c7683795cb6378991069046e3c3a0dc8512')
        self.assertEqual(lock['start'],sha(folder/'start.json'))
        for f,digest in plan['files'].items():
            self.assertEqual(sha(ROOT/f),digest,f)
        self.assertEqual(report,dict(study.summarize(rows),lock=sha(folder/'lock.json'),
                                     scores=sha(folder/'scores.json')))
        self.assertEqual((report['calls'],report['detected'],report['timely_200_ms']),(92,92,92))
        self.assertEqual((report['stable'],report['accurate'],report['corroborated']),(39,15,25))
        self.assertEqual((report['functional'],report['strict']),(9,9))
        self.assertFalse(report['passed'] or report['authority'] or report['qualification'])
        slow = deepcopy(rows)
        for pair in slow.values():
            if pair:
                pair['post']['ms'] = 250.
        after = study.summarize(slow)
        self.assertEqual(after['functional'],9)
        self.assertEqual(after['strict'],0)
        slow[study.NAMES[0]] = None
        with self.assertRaises(ValueError):
            study.summarize(slow)


if __name__=='__main__':
    unittest.main()
