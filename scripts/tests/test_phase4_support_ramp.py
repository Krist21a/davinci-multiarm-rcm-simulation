"""Synthetic paired readbacks. No motion or completion credit."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_support_ramp as drive

CASE = drive.fixture.Condition('ep1',1,'relax_large',.0001,'probe_1_0')


class SupportRamp(unittest.TestCase):
    def setUp(self):
        self.world = SimpleNamespace(u=np.array([1.,0.,0.]),steps=self.advance)
        self.port = SimpleNamespace(w=self.world,data={})
        self.now = drive.Instant(0,353,17.65,16,True,True,2)
        self.tcp = np.stack([np.eye(3,4)]*2)
        self.tcp[:,:,3] = [[-.008,.001,-.5],[.008,.002,-.5]]
        self.origin = self.tcp.copy()
        self.sent = []
        self.refused = self.shift = False
        self.enterContext(patch.object(drive.fixture,'checkpoint',return_value=dict(steps=353,stamp=17.65)))
        self.enterContext(patch.object(drive,'frames',side_effect=lambda w:self.tcp.copy()))
        self.solve = self.enterContext(patch.object(drive,'joint_solution',
            side_effect=lambda w,arm,point,axis,normal:np.r_[point,[0.,0.,0.]]))
        self.drive = drive.Ramp(self.port,lambda:self.now,self.send)

    def send(self,arm,q,before):
        self.assertEqual(before,self.now)
        self.assertEqual(self.solve.call_count%2,0)
        self.sent.append(arm)
        if self.refused and arm=='psm3':
            return False
        self.tcp[drive.ARMS.index(arm),:,3] = q[:3]
        return True

    def advance(self,n):
        self.now = replace(self.now,stamp=self.now.stamp+.05*n,tick=self.now.tick+n,epoch=self.now.epoch+1)
        if self.shift:
            self.tcp[1,1,3] += .0001

    def test_relax_then_recover(self):
        self.drive.relax(CASE)
        self.assertEqual(self.sent,list(drive.ARMS)*5)
        self.assertEqual(self.now.tick,363)
        self.assertTrue(drive.fixture.receipt(CASE,self.drive.events))
        np.testing.assert_allclose(self.tcp[:,0,3],[-.0065,.0065])
        self.assertTrue(all(x['readback'] and x['residual_mm']<1.e-8 for x in self.drive.events))
        with self.assertRaises(ValueError):
            self.drive.relax(CASE)
        for i in range(10):
            self.assertEqual(self.drive.recover(.00015,self.now),self.now)
        np.testing.assert_allclose(self.tcp,self.origin,atol=1.e-12)
        with self.assertRaises(ValueError):
            self.drive.recover(.00001,self.now)

    def test_wrong_time_or_role(self):
        for s in ('nominal','view_bias','occlusion_fixed','occlusion_moving'):
            with self.assertRaises(ValueError):
                self.drive.relax(replace(CASE,scenario=s))
        with self.assertRaises(ValueError):
            self.drive.recover(-.0003,self.now)
        with self.assertRaises(ValueError):
            self.drive.recover(.0001,replace(self.now,closed=False))
        self.assertFalse(self.sent)

    def test_both_solutions_before_first_command(self):
        self.solve.side_effect = [np.zeros(6),ValueError('unreachable')]
        with self.assertRaises(ValueError):
            self.drive.relax(CASE)
        self.assertFalse(self.sent)
        self.assertTrue(self.drive.failed)

    def test_second_refusal_blocks_step(self):
        self.refused = True
        with self.assertRaises(ValueError):
            self.drive.relax(CASE)
        self.assertEqual(self.now.tick,353)
        self.assertEqual([v['accepted'] for v in self.drive.events],[True,False])
        self.assertFalse(any(v['readback'] for v in self.drive.events))
        with self.assertRaises(ValueError):
            self.drive.recover(.0001,self.now)

    def test_actual_readback_and_direction(self):
        self.shift = True
        with self.assertRaises(ValueError):
            self.drive.relax(CASE)
        self.assertEqual(len(self.sent),2)
        self.assertTrue(self.drive.failed)
        with self.assertRaises(ValueError):
            drive.targets(self.origin,-self.world.u,.001)
        with self.assertRaises(ValueError):
            drive.targets(self.origin,self.world.u,.002)
        wrong = self.origin.copy()
        wrong[0,:,:2] *= -1
        with self.assertRaises(ValueError):
            drive.readback(self.origin,self.world.u,0.,wrong)


if __name__=='__main__':
    unittest.main()
