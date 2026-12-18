"""Direction checks use two fresh near measurements and both distinct parked poses."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_pair_heading_replay as study
from phase4_pair_heading_replay import camera,read,sha


class CrossedHeading(unittest.TestCase):
    def setUp(self):
        u,v = np.eye(3)[:2]
        self.axis = lambda angle: study.old.rotate(u,v,angle)
        self.ref = dict(axes=np.eye(3),digest='initial')
        self.views = [dict(u=u,v=v,prefix=5,digest=k) for k in '0123']
        self.plan = dict(digests=['0','1'],views=self.views[:2],prefix=5)
        self.shots = [dict(digest=k,axis=v) for k in '23']

    def evaluate(self,mode='cross'):
        return camera.estimate(self.plan,self.views[2:],self.ref,self.shots,mode=mode)

    def test_both_poses_required(self):
        for mode in ('cross','leave'):
            _,details = self.evaluate(mode)
            self.assertEqual(details['group_drift_deg'],[0.]*5)
        self.shots.reverse()
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'7adadc4a2d4c46027e96c2f2239f93b41b59e03cc84ac034d80e21fb84ef2d86')
        self.assertEqual(sha(root/'lock.json'),'2756ee39e3b7ed78c6ddba2235b51ff7fbd48406dd32418a22307d07407eda8a')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['slots'],report['pairs'],report['selected']),(40,32,'cross'))
        self.assertEqual(report['stats']['cross']['false_accepts'],0)
        self.assertEqual(report['stats']['cross']['exact'],32)
        self.assertTrue(report['passed'])
        self.assertFalse(report['qualification'] or report['authority'] or report['new_cuts'])
        self.shots.reverse()
        self.views[2]['digest'] = self.shots[0]['digest'] = '1'
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_cross_veto_even_when_group_mean_is_in_range(self):
        self.plan['views'][0]['v'] = self.axis(2.4)
        self.plan['views'][1]['v'] = self.axis(1.)
        self.views[2]['v'] = self.shots[0]['axis'] = self.axis(2.2)
        self.views[3]['v'] = self.shots[1]['axis'] = self.axis(1.)
        self.assertLess(study.visible.estimate(self.plan,self.views[2:],self.ref)[1]['drift_deg'],2.)
        with self.assertRaisesRegex(ValueError,'uncorroborated'):
            self.evaluate()

    def test_missing_and_bad_axes(self):
        self.shots[0]['axis'] = self.axis(0.)*1.1
        with self.assertRaises(ValueError):
            self.evaluate()
        self.shots[0].pop('axis')
        with self.assertRaises(ValueError):
            self.evaluate()
        self.shots[0]['axis'] = self.axis(0.)
        self.views[3]['v'] = self.axis(2.1)
        with self.assertRaisesRegex(ValueError,'raw direction spread'):
            self.evaluate()
