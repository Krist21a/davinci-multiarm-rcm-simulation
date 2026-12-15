"""Strict timing includes reset and both workers. No older frame may complete a new pair."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys
from threading import Barrier
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_work_timing as speed
from phase4_work_timing import pair, read, sha


class Timing(unittest.TestCase):
    def test_paired_order_over_four_passes(self):
        for k in range(18):
            orders = [speed.order(i,k) for i in range(4)]
            self.assertEqual(orders.count(('serial','parallel')),2)
            self.assertEqual(orders.count(('parallel','serial')),2)
            self.assertNotEqual(orders[0],speed.order(0,k+1))

    def test_two_independent_channels_overlap_but_wait_for_both(self):
        barrier = Barrier(2,timeout=5.)
        def read_one(reader,packet):
            barrier.wait()
            return reader
        with (ThreadPoolExecutor(2) as pool, patch.object(pair.entry,'expose',read_one),
              patch.object(pair.entry,'pixel_digest',return_value='one')):
            self.assertEqual(pair.observe((),1,2,pool),('one',1,2))
            with self.assertRaises(ValueError):
                pair.observe((),1,1,pool)

    def test_wrong_frame_replay_or_mutable_input_is_rejected(self):
        x = np.zeros(1)
        stream = pair.Stream(None,None,1,2)
        q = np.zeros(6)
        with self.assertRaises(ValueError):
            stream.measure((x,),'a',1.,q,'a',1.)
        x.flags.writeable = False
        for code,stamp in [('b',1.),('a',2.)]:
            with self.assertRaises(ValueError):
                stream.measure((x,),'a',1.,q,code,stamp)
        edge = dict(issue=None,call=dict(observation=dict(digest='other')))
        with patch.object(pair,'observe', return_value=('pixel',edge,edge)):
            with self.assertRaisesRegex(ValueError,'mixed reader'):
                stream.measure((x,),'a',1.,q,'a',1.)
            with self.assertRaisesRegex(ValueError,'stale'):
                stream.measure((x,),'a',1.,q,'a',1.)
            with self.assertRaisesRegex(ValueError,'reused'):
                stream.measure((x,),'b',2.,q,'b',2.)

    def test_full_clock_rounding_and_availability(self):
        cases = [dict(passed=(n <= 2)) for n in range(5)]
        self.assertTrue(speed.interval(200_000_000,100_000_000,True,cases))
        self.assertFalse(speed.interval(1,100_000_001,True,cases))
        self.assertFalse(speed.interval(1,1,False,cases))
        self.assertFalse(speed.interval(200_000_001,1,True,cases))
        self.assertFalse(speed.interval(1,200_000_001,True,cases))
        self.assertEqual(speed.stats(range(1,73)),dict(median=36.5,p95=69,maximum=72))

    def test_no_unreported_gap_or_substitution(self):
        ref = dict(image='a',pixels='b',stamp=4.,signature=dict(blade='c',edge='d',pose='e'))
        row = dict(deepcopy(ref),compatible=True,issue=None,edge_ms=1.,blade_ms=2.,
                   ns=dict(wall=4_000_000,sensors=2_000_000,original=1_000_000,assisted=1_000_000))
        self.assertTrue(speed.matched(row,ref))
        row['signature']['pose'] = 'different'
        self.assertFalse(speed.matched(row,ref))
        row.update(compatible=False,issue='late',signature=None)
        self.assertFalse(speed.matched(row,ref))
        with self.assertRaises(ValueError):
            speed.matched(dict(row,pixels='r'),ref)
        row['ns']['wall'] -= 1
        with self.assertRaises(ValueError):
            speed.matched(row,ref)


if __name__ == '__main__':
    unittest.main()
