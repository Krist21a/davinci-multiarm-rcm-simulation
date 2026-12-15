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
import phase4_mapped_work as audit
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
        data = read(audit.BASELINE/'scores.json')
        for slot in audit.SLOTS:
            group = data[slot]
            group.update(same_usage=True,same_script=True,
                         settings={k:dict(before=False,during=True,after=False) for k in audit.KEYS})
            for m in group['measurements']:
                m['host_ns']['rgb'] //= 2
        return data,read(audit.BASELINE/'scores.json')

    def test_required_sensor_saving_counts_real_combined_time(self):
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
        data,old = self.sample()
        for slot,group in data.items():
            for m,ref in zip(group['measurements'],old[slot]['measurements'],strict=True):
                h = m['host_ns']
                h['lens'] += ref['host_ns']['rgb']-h['rgb']
        result = audit.summarize(data)
        self.assertTrue(result['comparison']['passed'])
        self.assertEqual(result['within_100ms'],0)
        self.assertFalse(result['passed'])


class Receipts(unittest.TestCase):
    home = live.HOME
    folder = home/'audit'

    def test_binding(self):
        plan = read(self.home/'start.json')
        lock = read(self.home/'shadow-lock.json')
        done = read(self.home/'finish.json')
        start = read(self.folder/'start.json')
        report = read(self.folder/'summary.json')
        data = read(self.folder/'scores.json')
        self.assertEqual(sha(self.folder/'summary.json'),'c209034d98517a40acc73ccd98e34ac4ffa482d13fe1cfebbc786705a05d5510')
        self.assertEqual(sha(self.folder/'scores.json'),report['scores'])
        self.assertEqual(sha(self.folder/'start.json'),report['start'])
        self.assertEqual(start['lock'],sha(self.home/'shadow-lock.json'))
        self.assertEqual(start['capture'],lock['capture'])
        self.assertEqual(lock['capture'],sha(self.home/'finish.json'))
        self.assertEqual(lock['start'],done['start'])
        self.assertEqual(done['start'],sha(self.home/'start.json'))
        self.assertEqual(start['source'],sha(live.PROOF))
        self.assertEqual(start['pairing'],sha(Path(audit.paired.__file__)))
        self.assertEqual(start['settling'],sha(Path(audit.reference.__file__)))
        self.assertEqual(start['guard'],sha(Path(audit.guard_audit.__file__)))
        self.assertEqual(start['build'],live.bench.BINARY)
        self.assertEqual(start['sensor'],sha(live.bench.HOME/'summary.json'))
        self.assertEqual(plan['module'],read(live.bench.HOME/'start.json')['module'])
        self.assertEqual(start['analysis'],sha(Path(audit.__file__)))
        self.assertEqual(start['replay'],sha(Path(audit.previous.__file__)))
        self.assertEqual(start['plan'],sha(live.SPEC))
        self.assertEqual(plan['protocol'],read(live.SPEC))
        self.assertEqual(start['previous'],plan['protocol']['previous'])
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
                case['rows'][1]['horizons']['lag'] += 1
            else:
                measures.pop()
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.summarize(group)

    def test_full_sensor_comparison(self):
        from statistics import median
        results = read(self.folder/'summary.json')
        baseline = read(live.CONTROL/'scores.json')
        data = read(self.folder/'scores.json')
        checks = results['comparison']
        for field in ('identical_records','identical_motion'):
            self.assertEqual(checks[field],2)
        self.assertEqual((checks['same_outputs'],checks['same_pixels']),(18,18))
        self.assertTrue(checks['equivalent'])
        for part,fields in [('buffers',('rgb','depth')),('combined',('render','rgb','depth')),
                            ('host',('total',)),('render',('render',))]:
            def intervals(source):
                return [sum(m['host_ns'][k] for k in fields) for s in live.SLOTS
                        for m in source[s]['measurements']]
            a,b = intervals(baseline),intervals(data)
            self.assertEqual(checks[part]['previous_ms'],median(a)/1.e6)
            self.assertEqual(checks[part]['packed_ms'],median(b)/1.e6)
            self.assertEqual(checks[part]['faster'],sum(x>y for x,y in zip(a,b,strict=True)))
        for slot in live.SLOTS:
            group = data[slot]
            self.assertTrue(group['same_usage'] and group['same_script'])
            self.assertEqual(group['steps_packed'],763)
            live.validate_settings(group['settings'])
        self.assertEqual(results['passed'],checks['passed'] and results['settled']
                         and results['within_100ms']==results['memory_100ms']==18)

    def test_no_motion_permission_from_single_tick_margin(self):
        summary = read(self.folder/'summary.json')
        comparison = summary['comparison']
        self.assertTrue(comparison['guard_passed'] and comparison['camera_passed'])
        self.assertEqual(comparison['settings_changed'],18)
        self.assertEqual(comparison['buffers']['faster'],18)
        self.assertEqual(comparison['combined']['faster'],16)
        self.assertEqual(comparison['host']['faster'],15)
        self.assertEqual((summary['within_100ms'],summary['within_200ms']),(0,2))
        self.assertTrue(summary['settled'])
        self.assertFalse(summary['passed'] or summary['motion_authority'] or summary['online_control'])
        self.assertEqual(summary['status'],'FAIL')
        self.assertEqual(summary['windows']['160']['continuous']['held'],6)
        case = read(self.folder/'scores.json')['view_5']['rows'][-1]
        self.assertEqual((case['index'],case['tick'],case['horizons']['lag']),(2,160,6))
        self.assertTrue(case['horizons']['continuous'])
        self.assertAlmostEqual(case['horizons']['continuous_mm'],.049467294178,places=11)
        self.assertLess(max(case['errors_mm'][:22]),.05)
        self.assertGreaterEqual(case['errors_mm'][22],.05)


if __name__ == '__main__':
    unittest.main()
