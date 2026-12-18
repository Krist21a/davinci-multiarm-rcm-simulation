"""The earlier heading needs both current exposures, the parked pair and raw spread."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_early_wall_replay as study
from phase4_early_wall_replay import logic,read,sha


class EarlyWall(unittest.TestCase):
    def setUp(self):
        u,v = np.eye(3)[:2]
        self.axis = lambda deg:study.old.rotate(u,v,deg)
        self.ref = dict(axes=np.eye(3),digest='zero')
        self.views = [dict(u=u,v=v,prefix=5,digest=k) for k in 'abcd']
        self.plan = dict(views=self.views[:2],digests=['a','b'],prefix=5)
        self.shots = [dict(digest=k,axis=v) for k in 'cd']

    def test_bad_binding(self):
        estimate = lambda shots:logic.estimate(self.plan,self.views[2:],self.ref,shots)
        estimate(self.shots)
        for item in [self.shots[::-1],self.shots[:1],[self.shots[0],dict(digest='d')],
                     [self.shots[0],dict(digest='d',axis=self.axis(2.01))],
                     [self.shots[0],dict(digest='d',axis=2.*self.axis(0))]]:
            with self.assertRaises(ValueError):
                estimate(item)

    def test_raw_spread_and_corrected_spread(self):
        for views in [self.views[2:],self.shots]:
            key = 'axis' if 'axis' in views[0] else 'v'
            views[0][key],views[1][key] = self.axis(1.1),self.axis(-1.)
            with self.assertRaises(ValueError):
                logic.estimate(self.plan,self.views[2:],self.ref,self.shots)
            views[0][key] = views[1][key] = self.axis(0.)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'1a3d21cfd8328cbce8c92991c160ecd3d53255623a5e398a40757d8a4bf4605c')
        self.assertEqual(sha(root/'lock.json'),'117921588956c80e127ddb213ec2f1d84fa6dd25d53aaada504becf8ae896e28')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['pairs'],report['recovered'],report['invalid']),(28,1,84))
        self.assertEqual(report['stats']['wall']['false_accepts'],0)
        self.assertTrue(report['passed'])
        self.assertFalse(report['authority'] or report['qualification'])
