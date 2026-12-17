"""Synthetic adapter tests. Keep per-pair feedback and all substep readbacks."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import test_phase4_support_ramp as rig
import phase4_smooth_support as smooth
import test_phase4_recovery_hold as reader


class Interpolation(unittest.TestCase):
    def setUp(self):
        self.host = h = rig.SupportRamp()
        self.addCleanup(h.doCleanups)
        h.setUp()
        h.port.commands = 0
        h.port.physical = lambda:h.now
        h.port.data['recovery'] = {}
        self.snapshot = lambda:replace(h.now,epoch=h.port.commands)
        self.drive = smooth.Ramp(h.port,self.snapshot,h.send)

    def test_exact_original_receipts(self):
        self.drive.relax(rig.CASE)
        self.assertEqual((len(self.drive.events),len(self.drive.motor.events)),(10,60))
        self.assertEqual((self.snapshot().tick,self.snapshot().epoch,self.host.now.epoch),(413,5,30))
        self.assertTrue(smooth.fixture.receipt(rig.CASE,self.drive.events))
        self.assertAlmostEqual(self.drive.total,-.0015)
        np.testing.assert_allclose(self.host.tcp[:,0,3],[-.0065,.0065])
        policy = smooth.optical.Recovery(reader.REF,self.snapshot())
        for n,error in enumerate((.6,.55,.32,0.,.01)):
            self.host.now = reader.next_sample(self.host.now)
            now = self.snapshot()
            choice = policy.consume(reader.observation(n,error),now,now)
            if choice['transition']=='RECOVER_TENSION':
                policy.execute(choice,now,self.drive.recover)
        self.assertAlmostEqual(policy.travel,.0015)
        self.assertTrue(policy.done)
        self.assertEqual(2*self.snapshot().epoch,len(self.drive.events))
        self.assertEqual(2*self.host.now.epoch,len(self.drive.motor.events))
        np.testing.assert_allclose(self.host.tcp,self.host.origin,atol=1.e-12)
        self.assertTrue(all(abs(x['step_m'])<=.00005 and x['readback'] for x in self.drive.motor.events))
        for i,row in enumerate(self.drive.events[::2]):
            selected = self.drive.motor.events[row['first']:row['last']:2]
            self.assertEqual(selected[0]['start'],row['start'])
            self.assertEqual(selected[-1]['end'],row['end'])
            self.assertAlmostEqual(sum(v['step_m'] for v in selected),row['step_m'])

    def test_no_credit_for_interrupted_pair(self):
        h = self.host
        def pause(n):
            h.advance(n)
            if h.now.epoch==3:
                h.refused = True
        h.world.steps = pause
        with self.assertRaises(ValueError):
            self.drive.relax(rig.CASE)
        self.assertTrue(self.drive.failed)
        self.assertEqual(self.snapshot().epoch,0)
        self.assertEqual(len(self.drive.motor.events),8)
        self.assertEqual([v['readback'] for v in self.drive.events],[False,False])
        with self.assertRaises(ValueError):
            self.drive.recover(.00005,self.snapshot())

    def test_step_bounds(self):
        for v in (.00005,.00011,.00015,-.0003):
            path = smooth.increments(v)
            self.assertAlmostEqual(sum(path),v)
            self.assertLessEqual(max(map(abs,path)),.00005)
        for v in (-.0001,.00016,0.,float('nan')):
            with self.assertRaises(ValueError):
                smooth.increments(v)


if __name__=='__main__':
    unittest.main()
