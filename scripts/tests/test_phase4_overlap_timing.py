"""Concurrent pixel validation may never release an unchecked optical result."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_overlap_timing as trial
from phase4_overlap_timing import overlap, pair, read, sha, readers


class Binding(unittest.TestCase):
    def test_digest_must_finish_and_reused_or_failed_inputs_stay_unavailable(self):
        started,finish = Event(),Event()
        data = (np.zeros(1),)
        data[0].flags.writeable = False
        def digest(arrays):
            started.set()
            self.assertTrue(finish.wait(5.))
            return 'pixels'
        def observe(arrays,constants):
            self.assertTrue(started.wait(5.))
            finish.set()
            return dict(value=1.)
        with (ThreadPoolExecutor(1) as pool, patch.object(overlap.work,'calibration',return_value=None),
              patch.object(overlap.work,'observe',observe),
              patch.object(overlap.bridge.optics,'fingerprint',digest)):
            reader = overlap.Checked(None,pool)
            self.assertEqual(reader.read(data),dict(value=1.,digest='pixels',bound=True))
            self.assertFalse(reader.read(data)['bound'])
            reader.reset()
            with patch.object(overlap.work,'observe',side_effect=ValueError('no edge')):
                self.assertFalse(reader.read(data)['bound'])
            self.assertFalse(reader.read(data)['bound'])
            reader.reset()
            self.assertTrue(reader.read(data)['bound'])
            with self.assertRaises(ValueError):
                reader.read((np.ones(1),))

    def test_only_one_consumer_for_same_joints_and_fixed_edge(self):
        q,axes,model,call = np.zeros(6),np.eye(3),object(),dict(bound=True)
        with patch.object(readers.direction,'orient',return_value='exact') as compute:
            edge = trial.Edge(model,q,axes)
            edge.start(call)
            with self.assertRaises(ValueError):
                edge.start(call)
            with self.assertRaises(ValueError):
                edge.take(model,q+1.,call,axes)
            with self.assertRaises(ValueError):
                edge.take(model,q,dict(call),axes)
            self.assertEqual(edge.take(model,q.copy(),call,axes),'exact')
            with self.assertRaises(ValueError):
                edge.take(model,q,call,axes)
            self.assertEqual(compute.call_count,1)
        with patch.object(readers.direction,'orient',side_effect=ValueError('weak edge')):
            edge = trial.Edge(model,q,axes)
            edge.start(call)
            with self.assertRaisesRegex(ValueError,'weak edge'):
                edge.take(model,q,call,axes)

    def test_stale_channel_cannot_start_second_frame(self):
        class Missing:
            failed = True
        with self.assertRaises(ValueError):
            overlap.dispatch(Missing(),None,None)

    def test_restore_original_checks_after_interruption(self):
        model = trial.sag.reach.constants()
        stream = pair.Stream(model,dict(rotation=np.eye(3)),None,None)
        old = readers.direction.orient,pair.observe,trial.batch.optics.tool_pose
        with patch.object(stream,'measure',side_effect=ValueError('interrupted')):
            with self.assertRaises(ValueError):
                trial.measure_overlap(stream,None,(),None,1.,np.zeros(6))
        self.assertEqual(old,(readers.direction.orient,pair.observe,trial.batch.optics.tool_pose))


class TimingArchive(unittest.TestCase):
    def test_no_missing_slow_call_and_exact_pose_signatures(self):
        home = trial.HOME
        result = read(home/'summary.json')
        self.assertEqual(sha(home/'summary.json'),'f46bef4e8649e493f7534107988f7cfd1968cc6c65d0550e435a0fcd06c7294c')
        self.assertEqual(sha(home/'lock.json'),result['lock'])
        ref = trial.prior.HOME/'reference.json'
        self.assertEqual(sha(ref),result['reference'])
        lock = read(home/'lock.json')
        self.assertEqual(sha(home/'start.json'),lock['start'])
        start = read(home/'start.json')
        self.assertEqual(start['protocol'],read(trial.SPEC))
        self.assertEqual(sha(trial.SPEC),trial.PIN)
        for k,v in start['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        for k,v in lock['files'].items():
            self.assertEqual(sha(home/k),v,k)
        rows = [row for name in lock['files'] for row in read(home/name)]
        measured = trial.summarize(rows,read(ref))
        self.assertTrue(all(result[k] == v for k,v in measured.items()))
        self.assertTrue(result['passed'])
        self.assertFalse(result['online'] or result['motion_authority']
                         or result['new_families'] or result['qualification'])
        for name,n,held in [('split',72,24),('overlap',72,24)]:
            values = measured['methods'][name]
            self.assertEqual((values['n'],values['matched'],values['within_100ms']),(72,72,n))
            self.assertEqual(values['windows']['38']['held'],held)
            self.assertEqual(values['windows']['30']['held'],24)
            self.assertLessEqual(values['timing_ms']['wall']['maximum'],100.)
        for bad in (rows[:-1],rows[::-1]):
            with self.assertRaises(ValueError):
                trial.summarize(bad,read(ref))
        rows[0]['method'] = 'unknown'
        with self.assertRaises(ValueError):
            trial.summarize(rows,read(ref))


if __name__ == '__main__':
    unittest.main()
