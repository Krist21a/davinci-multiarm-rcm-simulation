"""Check the complete isolated WORK replay, frame binding and fail-closed behavior."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/analysis'))
import phase4_work_channel_replay as replay

work = replay.work
HOME = ROOT/'validation/task/phase4_work_channel_v1'


class WorkChannel(unittest.TestCase):
    def test_locked_replay(self):
        summary = replay.read(HOME/'summary.json')
        lock = replay.read(HOME/'lock.json')
        start = replay.read(HOME/'start.json')
        self.assertEqual(replay.sha(HOME/'summary.json'), '2ef76407a7315fd52d4d9bfdd65e29df5ecea3a0fad1b7cbe7af52834bf17337')
        self.assertEqual(summary['lock'], replay.sha(HOME/'lock.json'))
        self.assertEqual(lock['start'], replay.sha(HOME/'start.json'))
        self.assertEqual(start['protocol'], replay.read(replay.SPEC))
        self.assertEqual(start['calibration'], work.CALIBRATION)
        for name,pin in start['sources'].items():
            self.assertEqual(replay.sha(ROOT/name), pin)
        self.assertEqual(start['frames'], replay.ORDER)
        self.assertEqual([k for k in replay.ORDER if k in replay.AIM], start['aims'])
        self.assertEqual(len(set(start['frames'])), 17)
        self.assertEqual(list(lock['files']), [f'view_{i}' for i in range(8)])
        self.assertEqual(list(lock['files']), [s['name'] for s in summary['slots']])
        self.assertEqual(summary['timing']['n'], 136)
        self.assertTrue(summary['passed'] and summary['posthoc'])
        self.assertFalse(summary['online'] or summary['qualification'] or summary['new_families'])
        self.assertEqual(summary['refusals'], dict(repeat=True,missing=True,shape=True,extra=True))
        self.assertEqual(len({s['band_m'] for s in summary['slots']}), 4)
        for slot in summary['slots']:
            self.assertTrue(slot['matched'] and slot['passed'])
            self.assertEqual((slot['missing'],slot['wrong'],slot['correct'],slot['checked']), (0,0,8,4))
            self.assertLessEqual(slot['worst_axis_deg'], 3.)
            self.assertEqual(slot['timing']['n'], 17)
            self.assertEqual(slot['timing']['late'], 0)
            self.assertLessEqual(slot['timing']['max_ms'], 200.)
            for key,n in dict(open=4,closed=13,front=13,point=8,displacement=8).items():
                metric = slot['errors'][key]
                self.assertEqual(metric['n'], n)
                self.assertTrue(metric['passed'])
                self.assertLessEqual(metric['p95_mm'], .25)
                self.assertLessEqual(metric['max_mm'], .40)

    def test_calibration_limits(self):
        for index, key in [(0, 'closed'), (1, 'near')]:
            params = deepcopy(replay.constants())
            del params[index][key]
            with self.assertRaises(ValueError):
                work.Observer(params)
        with self.assertRaises(ValueError):
            work.calibration([*replay.constants(), {'slot': 3}])

    def test_open_blade_no_front_or_target(self):
        fake = dict(jaw='open',tip_m=[0.,0.,.13],front_m=[0.,0.,.14])
        with patch.object(work.chart.prior.tip, 'estimate', return_value=fake), \
             patch.object(work.chart, 'calibrated', side_effect=AssertionError):
            result = work.observe((None,)*3, replay.constants())
        self.assertEqual(result['jaw'], 'open')
        for key in ('front_m', 'chart', 'landmark'):
            self.assertIsNone(result[key])

    def test_repeat_of_an_earlier_frame_and_missing_depth_invalidate_sequence(self):
        observer = work.Observer(replay.constants())
        first = (np.array([1], np.uint8),)
        second = (np.array([2], np.uint8),)
        third = (np.array([3], np.uint8),)
        with patch.object(work, 'observe', return_value=dict(jaw='closed')) as obs:
            for data in (first, second):
                self.assertTrue(observer.read(data)['bound'])
            for data in (first, third):
                self.assertEqual(observer.read(data), work.unknown(work.bridge.optics.fingerprint(data)))
            self.assertEqual(obs.call_count, 2)
            observer.reset()
            obs.side_effect = KeyError('front_m')
            self.assertFalse(observer.read(first)['bound'])
            obs.side_effect = None
            self.assertFalse(observer.read(second)['bound'])
            observer.reset()
            self.assertTrue(observer.read(second)['bound'])

    def test_invalid_reply_and_exceeded_deadline_suppress_all_coordinates(self):
        inputs = (np.zeros((2,2,3), np.uint8), np.ones((2,2), np.float32), np.ones((2,2), bool))
        correct = work.bridge.optics.fingerprint(inputs)
        for digest, ms, bound in [(correct, 200, True), (correct, 201, False), ('stale', 1, False)]:
            camera = work.Camera.__new__(work.Camera)
            camera.proc = Mock()
            camera.buffer = tuple(np.empty_like(a) for a in inputs)
            camera.fault = False
            camera.receive = Mock(return_value=dict(digest=digest, bound=True, tip_m=[1.,2.,3.]))
            with patch.object(work, 'perf_counter_ns', side_effect=[0,1,ms*1000000]):
                packet = camera.read(inputs)
            self.assertEqual(packet['result']['bound'], bound)
            self.assertEqual(packet['late'], ms>200)
            self.assertEqual(camera.fault, not bound)
            if not bound:
                self.assertEqual(packet['result'], work.unknown(correct))
                self.assertEqual(camera.read(inputs)['result'], work.unknown(None))
                self.assertEqual(camera.receive.call_count, 1)

    def test_timeout_discards_the_delayed_pipe(self):
        camera = work.Camera.__new__(work.Camera)
        camera.proc, camera.pool = Mock(), Mock()
        camera.pool.submit.return_value.result.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            camera.receive(.01)
        camera.proc.kill.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
