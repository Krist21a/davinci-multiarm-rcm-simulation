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


class Receipts(unittest.TestCase):
    home = audit.HOME
    folder = home/'audit'

    def test_binding(self):
        plan = read(self.home/'start.json')
        lock = read(self.home/'shadow-lock.json')
        done = read(self.home/'finish.json')
        start = read(self.folder/'start.json')
        report = read(self.folder/'summary.json')
        data = read(self.folder/'scores.json')
        self.assertEqual(sha(self.folder/'summary.json'),'5403ff2f0e0a5d0166022893c5f5c764d5a8d7aed7a338daa5fb7a7c02706575')
        self.assertEqual(sha(self.folder/'scores.json'),report['scores'])
        self.assertEqual(sha(self.folder/'start.json'),report['start'])
        self.assertEqual(start['lock'],sha(self.home/'shadow-lock.json'))
        self.assertEqual(start['capture'],lock['capture'])
        self.assertEqual(lock['capture'],sha(self.home/'finish.json'))
        self.assertEqual(lock['start'],done['start'])
        self.assertEqual(done['start'],sha(self.home/'start.json'))
        self.assertEqual(start['analysis'],sha(Path(audit.__file__)))
        self.assertEqual(start['latency'],sha(Path(audit.lag.__file__)))
        self.assertEqual(start['plan'],sha(audit.live.SPEC))
        self.assertEqual(plan['protocol'],read(audit.live.SPEC))
        self.assertEqual(start['refresh'],plan['protocol']['refresh'])
        for file,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/file),pin,file)
        self.assertEqual(list(lock['files']),audit.SLOTS)
        for slot in audit.SLOTS:
            receipt = done['slots'][slot]
            self.assertEqual(receipt['uncut'],receipt['final'])
            self.assertEqual(receipt['preload'],plan['preloads'][slot])
            self.assertEqual(list(lock['files'][slot]),audit.KEYS)
            for record in data[slot]['measurements']:
                self.assertEqual(lock['files'][slot][record['key']],record['shadow'])
        for k,v in audit.summarize(data).items():
            self.assertEqual(report[k],v,k)
        self.assertTrue(report['live_observations'])
        for k in ('new_families','online_control','motion_authority','qualification','proposed_stage_executed'):
            self.assertFalse(report[k],k)

    def test_changed_record_or_missing_clock_is_rejected(self):
        for field in ('stamp','image','cost','delay','missing'):
            group = read(self.folder/'scores.json')
            case = group[audit.SLOTS[0]]
            measures = case['measurements']
            if field=='stamp':
                measures[1]['finished_stamp'] += .05
            elif field=='image':
                measures[2]['image'] = measures[1]['image']
            elif field=='cost':
                measures[3]['host_ns']['total'] -= 1
            elif field=='delay':
                case['comparisons'][1]['delayed']['ticks'] += 1
            else:
                measures.pop()
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.summarize(group)

    def test_measured_limits_and_sag_failure_are_retained(self):
        report = read(self.folder/'summary.json')
        data = read(self.folder/'scores.json')
        self.assertEqual(report['status'],'FAIL')
        self.assertFalse(report['passed'])
        self.assertEqual((report['matched'],report['memory_100ms'],report['within_100ms'],
                          report['within_200ms']),(18,18,0,0))
        self.assertEqual(report['paused']['spatial'],18)
        self.assertEqual(report['paused']['incorrect'],0)
        self.assertTrue(all(report['paused']['coverage'].values()))
        self.assertFalse(report['paused']['passed'])
        self.assertEqual(report['paused']['windows']['30']['held'],6)
        self.assertEqual(report['paused']['windows']['38']['held'],5)
        failed = []
        for slot,group in data.items():
            self.assertEqual(group['agreement'],dict(node_mm=0.,tcp_mm=0.))
            for arm in ('psm1','psm3'):
                grip = group['support'][arm]
                self.assertGreaterEqual(grip['retained'],3)
                self.assertGreaterEqual(grip['min_deep_nodes'],2)
                self.assertGreaterEqual(grip['deepest_mm'],2.5)
            for record in group['measurements']:
                ns = record['host_ns']
                self.assertGreater(ns['render']+ns['rgb']+ns['depth'],100_000_000)
                self.assertGreater(ns['total'],200_000_000)
                self.assertEqual(record['candidate'],record['reference'])
            for item in group['comparisons']:
                self.assertTrue(item['delayed']['over_budget'])
                self.assertFalse(item['delayed']['passed'])
                timing = item['timing']
                if not timing['passed']:
                    failed.append((slot,item['first'],item['second']))
                    self.assertGreaterEqual(timing['change_mm'],.05)
                    self.assertLess(timing['worst_mm'],.05)
                    self.assertGreaterEqual(timing['fixed_mm'][9],.05)
        self.assertEqual(failed,[('view_7','004_work','005_work')])


if __name__ == '__main__':
    unittest.main()
