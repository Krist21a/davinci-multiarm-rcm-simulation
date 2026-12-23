"""The correction changes dispatch only. Wrong time, pose, serial or phase must still stop."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k) for k in ('task','analysis','vision','learn','build')]
import phase4_field_bite_retry as retry


class ArrivalRoute(unittest.TestCase):
    def test_real_method_resolution(self):
        self.assertEqual(retry.verify_dispatch(),[('approach',0),('approach',1),('placement',2),('placement',3)])
        self.assertIs(retry.Trial.approach,retry.original.Trial.approach)
        self.assertIs(retry.Trial.third,retry.original.Trial.third)
        self.assertIs(retry.World,retry.original.World)
        self.assertIs(retry.reserve,retry.original.reserve)

    def test_unverified_pose(self):
        for i,t in enumerate(retry.stage.TIMES):
            for fault in ('step','witness','position','serial','action'):
                with self.subTest(i=i,fault=fault):
                    trial = object.__new__(retry.Trial)
                    trial.raw = range(t+int(fault=='step'))
                    trial.w = SimpleNamespace(position=16+int(i>=2)+int(fault=='position'),
                                              receiver=SimpleNamespace(sequence=20+i+int(fault=='serial')))
                    action = {} if (i>=2)!=(fault=='action') else None
                    trial.data = dict(placement=dict(witnesses=list(range(i+int(fault=='witness'))),action=action))
                    with self.assertRaisesRegex(ValueError,'arrival at wrong pose'):
                        trial.acquire_near(None,None,None,i)
        for bad in (-1,4,True,1.0):
            with self.assertRaisesRegex(ValueError,'invalid arrival index'):
                retry.Trial.acquire_near(None,None,None,None,bad)

    def test_exposure_timing(self):
        task = retry.original
        self.assertEqual(task.STEPS,tuple(task.BASE+v for v in task.chain.STEPS[4:]))
        for i,t in enumerate(task.STEPS):
            row = dict(steps=t,stamp=2.,shutter=dict(serial=25+i,stamp=2.),digest='abc',work_digest='w',epoch=1)
            for bad in (dict(steps=t-1),dict(stamp=2.05),dict(work_digest='abc'),dict(epoch=2),
                        dict(shutter=dict(serial=24+i,stamp=2.))):
                with self.assertRaisesRegex(ValueError,'changed stroke image'):
                    task.inspect(dict(row,**bad),dict(result=dict(digest='abc')),None,i,dict(shutter=dict(epoch=1)),None)
