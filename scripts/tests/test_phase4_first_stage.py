"""Reject stale shutters, hidden motion, cut projections used as commands and lost support."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn')]
import run_phase4_first_stage as live
from run_phase4_first_stage import near as control,sha,read,SLOTS
from phase4_near_stage_audit import reach,geo


class FirstStage(unittest.TestCase):
    def setUp(self):
        self.model,limits,_ = reach.constants()
        self.q = np.array([2.,-1.6,.012,-.12,-.25,.035])
        stage = self.model.pose(self.q)
        self.u,self.v,_ = geo.aligned_basis(self.model,stage)
        self.t = stage[:,3]-[0.,0.,.13]
        self.front = stage[:,3]+.005*self.v
        self.stream = control.Sequence(self.model,limits,dict(cam_R=np.eye(3),cam_t=self.t))
        self.q[2] -= .002

    def step(self,i,**changes):
        tip = self.model.pose(self.q)[:,3]-self.t
        borders = np.zeros((2,6,3))
        borders[1,:,0] = .014
        borders[:,:,2] = .13
        stamp = .05*control.STEPS[i]
        digest = str(i)*64
        row = dict(u=self.u,v=self.v,chord=[self.u,self.v],depth_check_mm=.1,half_mm=.31,
                   tip_m=tip if i>1 else None,front_m=self.front-self.t,borders=borders,
                   observed=True,jaw='closed',bound=True,samples=100,length_mm=11.3,digest=digest,
                   state='near' if i in (4,5,6,7) else 'remote')
        if i in (4,5,6,7):
            target = self.front-self.t+.00209*self.v+changes.pop('offset',0.)*self.u
            chart = dict(axes=[self.u,self.v,np.cross(self.u,self.v)],depth_check_mm=.1,half_mm=.31,
                         samples=1000,far_m=self.front-self.t+.0113*self.v)
            mark = dict(prefix=0,cross_checked=False,point_m=target,displacement_m=target-tip)
            row['detail'] = dict(mode='measured',jaw='closed',uncut_hypothesis=True,landmark=mark,
                                 chart=chart,tip_m=tip,front_m=self.front-self.t)
        elapsed = changes.pop('elapsed',195.)
        row.update(changes)
        answer = self.stream.observe(control.ORDER[i],stamp,self.q,digest,dict(ms=40.,late=False,result=row))
        q = self.stream.consume(stamp,self.q,True,elapsed)
        if i in (1,3,5,7):
            np.testing.assert_array_equal(q,answer['goal_q'])
            self.q = q
        else:
            self.assertIsNone(q)
        return answer

    def test_adjust_only_then_confirm_actual_start(self):
        records = [self.step(i) for i in range(9)]
        self.assertTrue(self.stream.confirmed)
        self.assertEqual(records[1]['goal_q'],records[7]['goal_q'])
        self.assertEqual(records[5]['goal_q'],records[5]['projection']['start_q'])
        self.assertGreater(records[5]['projection']['closed_mm'],.05)
        for i in range(4,8):
            projection = records[i]['projection']
            self.assertLessEqual(projection['travel_mm'],3.)
            self.assertNotEqual(records[i].get('goal_q'),projection['hypothetical_q'])
            if i>=6:
                self.assertEqual(projection['start_q'],records[5]['goal_q'])
                self.assertEqual(projection['closed_mm'],0.)
        with self.assertRaises(ValueError):
            self.step(8)

    def test_failed_frame_ends_the_trial(self):
        for i in (5,6,7):
            for change in (dict(offset=.000051),dict(elapsed=200.001),dict(detail=None),
                           dict(digest='2'*64),dict(state='remote'),dict(jaw='open')):
                self.setUp()
                for j in range(i):
                    self.step(j)
                with self.assertRaises(ValueError):
                    self.step(i,**change)
                self.assertFalse(self.stream.confirmed)
                self.assertIsNone(self.stream.pending)
                with self.assertRaises(ValueError):
                    self.step(i)

    def test_no_advance_when_closed_goal_cannot_be_measured(self):
        for i in range(6):
            self.step(i)
        self.q[2] += .00001
        with self.assertRaisesRegex(ValueError,'unexpected arm position'):
            self.step(6)
        self.assertIsNone(self.stream.pending)
        self.assertFalse(self.stream.confirmed)

if __name__=='__main__':
    unittest.main()
