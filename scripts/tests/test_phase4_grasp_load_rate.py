"""The two cadences must have identical displacement, elapsed ticks and limits."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k) for k in ('analysis','task','vision','tests')]
import phase4_grasp_load_rate as study
from phase4_grasp_load_rate import read,sha,engine


class MatchedLoads(unittest.TestCase):
    def test_preserve_both_arms_and_waypoints(self):
        world = SimpleNamespace(u=np.eye(3)[0],v=np.eye(3)[1],
                                poses=np.tile(np.eye(3,4),(32,2,1,1)),
                                tcp=np.tile(np.eye(3,4),(128,2,1,1)))
        world.tcp[:,:,:,3] = .001*np.minimum(np.arange(128)//2+1,4)[:,None,None]*(
            np.array([-.05,.05])[None,:,None]*world.u)
        world.path = lambda p,r: engine.OpenReplay.path(world,p,r)
        for mode,amount in study.LOADS.items():
            a,b = [study.path(world,mode,r) for r in ('pulse','even')]
            np.testing.assert_array_equal(a[:engine.PRE+353],b[:engine.PRE+353])
            np.testing.assert_allclose(a[engine.PRE+364::12],b[engine.PRE+364::12],atol=1.e-12)
            np.testing.assert_allclose(a[-6:],b[-6:],atol=1.e-12)
            self.assertGreater(np.linalg.norm(a[engine.PRE+353]-b[engine.PRE+353]),0.)
            moved = (a[engine.PRE+7,:,0,3]-a[engine.PRE-1,:,0,3])*1e3
            np.testing.assert_allclose(moved,[-amount[0],amount[1]])

    def test_transfer_and_hold_follow_selected_load(self):
        row = dict(mode='right',rate='pulse',geometry=dict(max_error_mm=1.e-10),
            result=dict(position_mm=study.POSITION,mode='pulse',last_tick=419,completed=True,alarms=[],
                        supported_mm=1.5,minimum_deep=[2,2],retained=[9,7],max_drift_mm=[.11,.09],
                        peak_strain=.12,transfer_mm=[.19,.21]))
        study.review(row,'right','pulse')
        with self.assertRaisesRegex(ValueError,'wrong load'):
            study.review(row,'left','pulse')
        row['result']['transfer_mm'][1] = .19
        with self.assertRaisesRegex(ValueError,'insufficient load'):
            study.review(row,'right','pulse')
        with self.assertRaisesRegex(ValueError,'incomplete factorial'):
            study.summarize({})

    def test_unconfirmed_pair(self):
        row = dict(mode='equal',rate='even',geometry=dict(max_error_mm=1.e-10),
                   result=dict(position_mm=study.POSITION,mode='even',last_tick=401,completed=False,
                               alarms=['psm3:slip'],supported_mm=.025*47,transfer_mm=[.19,.19]))
        study.review(row,'equal','even')
        row['rate'] = row['result']['mode'] = 'pulse'
        with self.assertRaisesRegex(ValueError,'changed stop'):
            study.review(row,'equal','pulse')

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'bafa5fe59e6441b3ab5e8dacaa95cb3967805c5cebcbe3974be0fb1060aa7408')
        self.assertEqual(sha(root/'lock.json'),'d1cc6caf9eae4bfa50372703a4ac822d437a98c6696641cd3506a3813da2e85a')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['trials'],report['controls'],report['completed']),(32,4,30))
        self.assertEqual(report['robust'],['right','both'])
        self.assertLess(report['groups']['right_pulse']['worst_mm'],.031)
        self.assertEqual(report['groups']['equal_pulse']['completed'],3)
        self.assertFalse(report['new_cuts'] or report['live_changes'] or report['authority'] or report['qualification'])
