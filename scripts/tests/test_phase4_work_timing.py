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


class Published(unittest.TestCase):
    def test_locked_profile_and_complete_order(self):
        home = speed.HOME
        result = read(home/'summary.json')
        self.assertEqual(sha(home/'summary.json'),'80ebb8af5f3818ba15c61596d5918f2c4f0c5dcfc415cc8d46fd53caa5677986')
        self.assertEqual(sha(home/'reference.json'),result['reference'])
        self.assertEqual(sha(home/'lock.json'),result['lock'])
        lock = read(home/'lock.json')
        self.assertEqual(sha(home/'start.json'),lock['start'])
        start = read(home/'start.json')
        self.assertEqual(start['protocol'],read(speed.SPEC))
        self.assertEqual(sha(speed.SPEC),speed.PIN)
        for k,v in start['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        for name,v in lock['files'].items():
            self.assertEqual(sha(home/name),v)
        self.assertFalse(result['online'] or result['motion_authority'] or result['qualification']
                         or result['new_families'] or result['passed'])
        base = read(speed.refresh.HOME/'estimates/summary.json')
        self.assertEqual((start['capture'],start['optical'],start['projections']),
                         (base['capture'],base['optical'],base['lock']))
        rows = [row for name in lock['files'] for row in read(home/name)]
        ref = read(home/'reference.json')
        summary = speed.summarize(rows,ref)
        self.assertTrue(all(result[k] == v for k,v in summary.items()))
        for method,held,late in [('serial',3,43),('parallel',15,0)]:
            group = summary['methods'][method]
            self.assertEqual((group['n'],group['matched'],group['within_100ms'],group['over_200ms']),
                             (72,72,0,late))
            self.assertEqual(group['windows']['38']['held'],held)
        for bad in (rows[:-1],rows[::-1],rows[:1]+rows[:-1]):
            with self.assertRaises(ValueError):
                speed.summarize(bad,ref)
        rows[0]['signature']['edge'] = 'changed'
        self.assertEqual(speed.summarize(rows,ref)['methods']['serial']['changed'],1)


if __name__ == '__main__':
    unittest.main()
