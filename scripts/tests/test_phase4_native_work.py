"""Camera integration tests with no simulator and no qualification inputs."""
from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','tests')]
import run_phase4_native_work as live
import phase4_native_work as audit
from run_phase4_native_work import camera,read,sha
from test_phase4_work_exposure import Sim


class Sensor(unittest.TestCase):
    def test_one_rgbd_transfer_matches_original_noise_and_restores_lens(self):
        left,right = [np.random.default_rng(4149551) for _ in range(2)]
        sim = Sim()
        def fetch(sensor,stamp,width,height):
            self.assertEqual((sensor,stamp,width,height),(4,1.,40,30))
            return sim.getVisionSensorImg(sensor)[0],sim.getVisionSensorDepth(sensor,1)[0]
        receiver = SimpleNamespace(sim=sim,fetch=Mock(side_effect=fetch),failed=False)
        with patch.dict(camera.packet.VIEWS,work=(40,30,36)):
            for i in range(9):
                meter = live.NativeClock(sim,receiver)
                ts,arrays = meter.acquire(4,left)
                stamp,old = camera.packet.acquire(Sim(),4,'work',right)
                self.assertEqual((stamp,sim.rendered,sim.size,sim.angle),(ts,i+1,[4,3],.5))
                self.assertEqual(receiver.fetch.call_count,i+1)
                self.assertEqual(list(meter.times),['render','rgb','depth','noise'])
                self.assertIsNone(meter.pending)
                self.assertEqual(left.bit_generator.state,right.bit_generator.state)
                for a,b in zip(arrays,old,strict=True):
                    np.testing.assert_array_equal(a,b,strict=True)
                with self.assertRaises(ValueError):
                    meter.getVisionSensorDepth(4,1)

    def test_rejects_wrong_camera_and_interrupted_transfer(self):
        sim = Sim()
        receiver = SimpleNamespace(sim=sim,failed=False,fetch=Mock(side_effect=ValueError('dropped')))
        with self.assertRaises(ValueError):
            live.NativeClock(Sim(),receiver)
        meter = live.NativeClock(sim,receiver)
        with self.assertRaises(ValueError):
            meter.getVisionSensorImg(1)
        with patch.dict(camera.packet.VIEWS,work=(40,30,36)), self.assertRaisesRegex(ValueError,'dropped'):
            meter.acquire(1,np.random.default_rng(5))
        self.assertEqual((sim.rendered,sim.size,sim.angle),(1,[4,3],.5))
        self.assertIsNone(meter.pending)

    def test_stop_closes_channel_even_if_simulation_raises(self):
        events = []
        @contextmanager
        def fake(sim):
            events.append('open')
            try:
                yield object()
            finally:
                events.append('close')
        owner = live.base.parent.joint.base
        original = live.base.UNCUT.UncutWorld
        with (patch.object(live.pipe,'channel',fake),patch.object(original,'start',lambda w:events.append('start')),
              patch.object(owner,'stop_simulation',side_effect=RuntimeError('stop')),live.instruments()):
            cls = live.base.UNCUT.UncutWorld
            world = cls.__new__(cls)
            world.sim = object()
            world.start()
            with self.assertRaisesRegex(RuntimeError,'stop'):
                owner.stop_simulation(None,world.sim)
            self.assertEqual(events,['open','start','close'])
        self.assertIs(original,live.base.UNCUT.UncutWorld)

    def test_matched_preparations_keep_the_original_limits(self):
        self.assertEqual(live.PIN,sha(live.SPEC))
        cfg = read(live.SPEC)
        for k,v in read(live.control.SPEC).items():
            if k not in ('id','previous'):
                self.assertEqual(cfg[k],v,k)
        self.assertEqual(cfg['previous'],sha(live.control.HOME/'audit/summary.json'))
        self.assertEqual(cfg['transport'],sha(live.stepped.HOME/'summary.json'))


class Comparison(unittest.TestCase):
    def sample(self):
        old = read(audit.BASELINE/'scores.json')
        data = read(audit.BASELINE/'scores.json')
        for slot in audit.SLOTS:
            data[slot]['agreement'] = dict.fromkeys(('nodes','tcp','u','v','rest'),True)
            for i,m in enumerate(data[slot]['measurements']):
                m['paired'] = dict(serial=i+1,original_pixels=m['pixels'],
                                   equal=dict.fromkeys(('rgb','depth','valid'),True))
                m['host_ns']['rgb'] //= 2
        return data,old

    def test_speed_does_not_replace_equivalence(self):
        data,old = self.sample()
        self.assertTrue(audit.compare(data,old)['passed'])
        for field in ('nodes','tcp','u','v','rest'):
            slot = data['view_5']
            slot['agreement'][field] = False
            self.assertFalse(audit.compare(data,old)['passed'])
            slot['agreement'][field] = True
        m = data['view_7']['measurements'][1]
        m['paired']['serial'] = 1
        with self.assertRaisesRegex(ValueError,'wrong paired exposure'):
            audit.compare(data,old)
        m['paired']['serial'] = 2
        m['paired']['equal']['depth'] = False
        with self.assertRaises(ValueError):
            audit.compare(data,old)
        m['pixels'] = '0'*64
        result = audit.compare(data,old)
        self.assertFalse(result['passed'])
        self.assertEqual(result['same_pixels'],17)

    def test_speed_threshold_and_time_alignment(self):
        data,old = self.sample()
        for i,m in enumerate(data['view_5']['measurements'][:4]):
            m['host_ns'] = old['view_5']['measurements'][i]['host_ns']
            self.assertEqual(audit.compare(data,old)['passed'],i<3)
        fresh,old = self.sample()
        fresh['view_5']['measurements'][2]['stamp'] += .05
        self.assertFalse(audit.compare(fresh,old)['passed'])


if __name__ == '__main__':
    unittest.main()
