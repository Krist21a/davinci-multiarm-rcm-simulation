"""Combined guard and mapped camera path, no rendering or motion in unit tests."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','tests')]
import run_phase4_mapped_work as live
from run_phase4_mapped_work import read,sha,camera
from test_phase4_work_exposure import Sim


class Sensor(Sim):
    omit = False
    def getBoolProperty(self,handle,name):
        assert handle == 4 and name == 'omitPacket1'
        return self.omit

    def setBoolProperty(self,handle,name,value):
        assert handle == 4 and name == 'omitPacket1'
        self.omit = value

    def handleVisionSensor(self,sensor):
        assert self.omit is True
        return super().handleVisionSensor(sensor)


class Combined(unittest.TestCase):
    def test_both_default_settings_preserve_the_original_packet(self):
        for old in (False,True):
            sim = Sensor()
            sim.omit = old
            def fetch(sensor,stamp,width,height):
                self.assertIs(sim.omit,old)
                return sim.getVisionSensorImg(sensor)[0],sim.getVisionSensorDepth(sensor,1)[0]
            reader = SimpleNamespace(sim=sim,settings=[],failed=False,fetch=Mock(side_effect=fetch))
            with patch.dict(camera.packet.VIEWS,work=(40,30,36)):
                for i in range(9):
                    meter = live.MappedClock(sim,reader)
                    stamp,data = meter.acquire(4,np.random.default_rng(i))
                    ts,original = camera.packet.acquire(Sim(),4,'work',np.random.default_rng(i))
                    self.assertEqual((stamp,sim.rendered,sim.size,sim.angle),(ts,i+1,[4,3],.5))
                    self.assertEqual(reader.fetch.call_count,i+1)
                    self.assertEqual(len(reader.settings),i+1)
                    self.assertIs(sim.omit,old)
                    for a,b in zip(data,original,strict=True):
                        np.testing.assert_array_equal(a,b,strict=True)
            rows = dict(zip(live.KEYS,reader.settings,strict=True))
            live.validate_settings(rows)
            rows[live.KEYS[2]]['after'] = not old
            with self.assertRaises(ValueError):
                live.validate_settings(rows)

    def test_restores_all_properties_on_render_failure(self):
        sim = Sensor()
        reader = SimpleNamespace(sim=sim,settings=[],failed=False,fetch=Mock())
        meter = live.MappedClock(sim,reader)
        with (patch.dict(camera.packet.VIEWS,work=(40,30,36)),
              patch.object(sim,'handleVisionSensor',side_effect=RuntimeError('render failed')),
              self.assertRaisesRegex(RuntimeError,'render failed')):
            meter.acquire(4,np.random.default_rng(1))
        self.assertEqual((sim.omit,sim.size,sim.angle,reader.settings),(False,[4,3],.5,[]))
        reader.fetch.assert_not_called()

    def test_same_guard_inputs_and_budget(self):
        cfg = read(live.SPEC)
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(cfg['previous'],sha(live.CONTROL/'summary.json'))
        self.assertEqual(cfg['source_proof'],sha(live.PROOF))
        self.assertEqual(cfg['sensor_test'],sha(live.bench.HOME/'summary.json'))
        for key,v in read(live.guard.SPEC).items():
            if key not in ('id','previous','paired_control','method','equivalence'):
                self.assertEqual(v,cfg[key],key)


class Comparison(unittest.TestCase):
    @staticmethod
    def sample():
        import phase4_mapped_work as audit
        data = read(audit.BASELINE/'scores.json')
        for slot in audit.SLOTS:
            group = data[slot]
            group.update(same_usage=True,same_script=True,
                         settings={k:dict(before=False,during=True,after=False) for k in audit.KEYS})
            for m in group['measurements']:
                m['host_ns']['rgb'] //= 2
        return data,read(audit.BASELINE/'scores.json')

    def test_required_sensor_saving_counts_real_combined_time(self):
        import phase4_mapped_work as audit
        data,old = self.sample()
        self.assertTrue(audit.compare(data,old)['passed'])
        for i,m in enumerate(data['view_5']['measurements'][:4]):
            m['host_ns']['render'] += 500_000_000
            report = audit.compare(data,old)
            self.assertEqual(report['buffers']['faster'],18)
            self.assertEqual(report['combined']['faster'],17-i)
            self.assertEqual(report['passed'],i<3)
        self.assertFalse(audit.compare(data,old)['camera_passed'])

    def test_changed_sensing_or_mechanics_denies_equivalence(self):
        import phase4_mapped_work as audit
        data,old = self.sample()
        for field in ('same_usage','same_script'):
            data['view_7'][field] = False
            result = audit.compare(data,old)
            self.assertFalse(result['equivalent'] or result['passed'])
            data['view_7'][field] = True
        data['view_7']['settings']['001_work']['during'] = False
        with self.assertRaises(ValueError):
            audit.compare(data,old)

    def test_speed_alone_cannot_pass_elapsed_time_or_drift(self):
        import phase4_mapped_work as audit
        data,old = self.sample()
        for slot,group in data.items():
            for m,ref in zip(group['measurements'],old[slot]['measurements'],strict=True):
                h = m['host_ns']
                h['lens'] += ref['host_ns']['rgb']-h['rgb']
        result = audit.summarize(data)
        self.assertTrue(result['comparison']['passed'])
        self.assertEqual(result['within_100ms'],0)
        self.assertFalse(result['passed'])


if __name__ == '__main__':
    unittest.main()
