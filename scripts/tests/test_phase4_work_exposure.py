"""Exposure boundary and exact host-clock tests. No live simulator needed."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import run_phase4_work_exposure as live
from run_phase4_work_exposure import read, sha
import phase4_work_exposure as audit


class Sim:
    visionfloatparam_perspective_angle = 8

    def __init__(self):
        self.size = [4,3]
        self.angle = .5
        self.time = 1.
        self.rendered = 0

    def getSimulationTime(self):
        return self.time

    def getObjectFloatParam(self,camera,key):
        return self.angle

    def getVisionSensorRes(self,camera):
        return list(self.size)

    def setObjectFloatParam(self,camera,key,value):
        self.angle = value

    def setIntArray2Property(self,camera,key,value):
        self.size = list(value)

    def handleVisionSensor(self,camera):
        self.rendered += 1

    def getVisionSensorImg(self,camera):
        return bytes(3*np.prod(self.size)),self.size

    def getVisionSensorDepth(self,camera,mode):
        return np.full(np.prod(self.size),.12,dtype='<f4').tobytes(),self.size


class Camera(unittest.TestCase):
    def test_one_render_and_identical_noise(self):
        sim = Sim()
        meter = live.CameraClock(sim)
        with patch.dict(live.packet.VIEWS,work=(40,30,36)):
            stamp,arrays = meter.acquire(1,np.random.default_rng(99))
            expected = live.packet.acquire(Sim(),1,'work',np.random.default_rng(99))[1]
        self.assertEqual((sim.rendered,sim.size,sim.angle,stamp),(1,[4,3],.5,1.))
        self.assertEqual(list(meter.times),['render','rgb','depth','noise'])
        for x,y in zip(arrays,expected):
            np.testing.assert_array_equal(x,y)
        with self.assertRaises(ValueError):
            meter.handleVisionSensor(1)

    def test_lens_and_converter_restored_on_failure(self):
        sim = Sim()
        original = live.packet.sensor_arrays
        with patch.object(sim,'getVisionSensorDepth',side_effect=RuntimeError('incomplete')):
            with self.assertRaises(RuntimeError):
                live.CameraClock(sim).acquire(1,None)
        self.assertEqual((sim.size,sim.angle),([4,3],.5))
        self.assertIs(live.packet.sensor_arrays,original)

    def test_stamp_joints_and_closed_jaws_are_all_mandatory(self):
        port = SimpleNamespace(q=lambda:np.zeros(6),grip=lambda:np.zeros(2),closed=lambda:True,closures=0)
        sim = Sim()
        self.assertEqual(live.stationary(sim,port,1.,port.q(),port.grip()),1.)
        for stamp,q,jaw in [(2.,0.,0.),(1.,.001,0.),(1.,0.,.001)]:
            with self.assertRaises(ValueError):
                live.stationary(sim,port,stamp,port.q()+q,port.grip()+jaw)
        port.closures = 1
        with self.assertRaises(ValueError):
            live.stationary(sim,port,1.,port.q(),port.grip())

    def test_no_hidden_wall_time(self):
        stages = dict.fromkeys(live.PHASES,10_000_000)
        ns = dict(stages,total=sum(stages.values()))
        timing = dict(edge_ms=2.,blade_ms=3.,ns=dict(wall=9_000_000,sensors=5_000_000,
                                                     original=3_000_000,assisted=1_000_000))
        live.validate_clock(ns,timing)
        for bad in (dict(ns,total=ns['total']-1),dict(ns,render=0),dict(ns,estimate=1),
                    dict(ns,depth=0,noise=20_000_000),dict(ns,estimate=8_000_000,initial=12_000_000)):
            with self.assertRaises(ValueError):
                live.validate_clock(bad,timing)
        with self.assertRaises(ValueError):
            live.validate_clock(ns,dict(timing,blade_ms=6.))


class ClientIsolation(unittest.TestCase):
    def test_client_main_guard_cannot_replace_exposure_guard(self):
        import run_phase4_work_exposure_v2 as runner
        with patch.object(sys.modules['__main__'],'require',lambda name:None,create=True):
            with runner.revision():
                self.assertIs(live.require,runner.ensure)
                self.assertEqual(live.OUT,runner.OUT)
                with self.assertRaisesRegex(ValueError,'clock gap'):
                    live.validate_clock({}, {})
        self.assertEqual(live.OUT,runner.FIRST)
        self.assertEqual(sha(runner.SPEC),runner.PIN)
        cfg = read(runner.SPEC)
        self.assertEqual(cfg,dict(read(live.SPEC),id=runner.ID,recovery=cfg['recovery']))
        self.assertEqual(cfg['recovery']['plan'],sha(live.SPEC))


class Deferred(unittest.TestCase):
    def test_latency_includes_both_results_and_rounds_up(self):
        timing = live.refresh.window(np.zeros((16,3)),np.zeros(3),np.zeros(3))
        for ns,tick in [(1,1),(50_000_000,1),(50_000_001,2),(100_000_001,3),(200_000_000,4)]:
            x = audit.delay_test(timing,1,ns,True)
            self.assertEqual(x['ticks'], tick)
            self.assertTrue(x['passed'])
            self.assertEqual(x['boundary'],8+tick)
        for a,b in [(1,200_000_001),(200_000_001,1)]:
            self.assertFalse(audit.delay_test(timing,a,b,True)['passed'])
        self.assertFalse(audit.delay_test(timing,1,1,False)['passed'])
        timing['fixed_mm'][11] = .05
        self.assertTrue(audit.delay_test(timing,1,100_000_000,True)['passed'])
        self.assertFalse(audit.delay_test(timing,1,100_000_001,True)['passed'])
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                audit.delay_test(timing,bad,1,True)


if __name__ == '__main__':
    unittest.main()
