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
        self.assertEqual(sha(self.folder/'summary.json'),'7f1ff391cedea0f94c6a6fb9277b285d39c0f658b588da8d5e9a0557d96c0b50')
        self.assertEqual(sha(self.folder/'scores.json'),report['scores'])
        self.assertEqual(sha(self.folder/'start.json'),report['start'])
        self.assertEqual(start['lock'],sha(self.home/'shadow-lock.json'))
        self.assertEqual(start['capture'],lock['capture'])
        self.assertEqual(lock['capture'],sha(self.home/'finish.json'))
        self.assertEqual(lock['start'],done['start'])
        self.assertEqual(done['start'],sha(self.home/'start.json'))
        self.assertEqual(start['analysis'],sha(Path(audit.__file__)))
        self.assertEqual(start['replay'],sha(Path(audit.previous.__file__)))
        self.assertEqual(start['settling'],sha(Path(audit.reference.__file__)))
        self.assertEqual(start['transport'],sha(live.stepped.HOME/'summary.json'))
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
        self.assertEqual(start['previous'],sha(audit.BASELINE/'summary.json'))
        self.assertEqual(report['n'],18)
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

    def test_report_binds_the_paired_time_and_unchanged_deadlines(self):
        from statistics import median
        report = read(self.folder/'summary.json')
        data = read(self.folder/'scores.json')
        old = read(audit.BASELINE/'scores.json')
        pair = report['comparison']
        self.assertEqual(report['passed'],bool(
            pair['passed'] and report['settled'] and report['within_100ms'] == report['memory_100ms'] == 18))
        self.assertEqual(pair['passed'],bool(
            pair['equivalent'] and pair['buffers']['faster'] >= 15 and
            pair['buffers']['ordinary_ms'] > pair['buffers']['native_ms']))
        def times(source,keys):
            return [sum(m['host_ns'][k] for k in keys)
                    for s in audit.SLOTS for m in source[s]['measurements']]
        for action,keys in [('buffers',('rgb','depth')),('host',('total',))]:
            left,right = times(old,keys),times(data,keys)
            self.assertEqual(len(left),18)
            savings = [x-y for x,y in zip(left,right,strict=True)]
            self.assertEqual(pair[action],dict(ordinary_ms=median(left)/1.e6,
                             native_ms=median(right)/1.e6,paired_saving_ms=median(savings)/1.e6,
                             faster=sum(ns>0 for ns in savings)))
        for limit in (100,200):
            self.assertEqual(report[f'within_{limit}ms'],sum(ns <= limit*1_000_000 for ns in times(data,('total',))))

    def test_matched_pixels_do_not_entitle_the_robot_to_move(self):
        summary = read(self.folder/'summary.json')
        pair = summary['comparison']
        self.assertTrue(pair['equivalent'] and pair['passed'])
        self.assertEqual((pair['identical_motion'],pair['same_pixels'],pair['same_outputs']),(2,18,18))
        self.assertEqual((pair['buffers']['faster'],pair['host']['faster']),(17,14))
        self.assertEqual((summary['spatial'],summary['matched'],summary['memory_100ms']),(18,18,18))
        self.assertEqual((summary['within_100ms'],summary['within_200ms']),(0,0))
        self.assertFalse(summary['settled'] or summary['passed'])
        self.assertEqual(summary['status'],'FAIL')
        case = read(self.folder/'scores.json')['view_5']['rows'][-1]
        self.assertEqual((case['index'],case['tick'],case['horizons']['lag']),(2,160,8))
        self.assertTrue(case['horizons']['paused'])
        self.assertFalse(case['horizons']['continuous'])
        self.assertLess(max(case['errors_mm'][:22]),.05)
        self.assertGreaterEqual(case['errors_mm'][22],.05)
        self.assertAlmostEqual(case['horizons']['continuous_mm'],.05100214,places=8)


if __name__ == '__main__':
    unittest.main()
