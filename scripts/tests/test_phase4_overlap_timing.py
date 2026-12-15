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


if __name__ == '__main__':
    unittest.main()
