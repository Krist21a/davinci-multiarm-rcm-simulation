"""Independent shutter checks with no access to stored raw arrays in the offline suite."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_open_window_replay as replay
from phase4_open_window_replay import eye,window,read,sha,summary


class OpenImages(unittest.TestCase):
    def setUp(self):
        self.images = tuple(np.zeros(shape,dtype) for shape,dtype in
                            [((*window.SHAPE,3),np.uint8),(window.SHAPE,'<f4'),(window.SHAPE,bool)])
        for a in self.images:
            a.flags.writeable = False
        self.point = [.01,.02,.12]
        self.shape = dict(jaw='open',width=14,samples=228,tip_m=self.point)
        self.detail = dict(observed=True,rough_m=self.point,tip_m=[.01,.02,.1201],edge_m=[.01,.03,.125])

    def measure(self):
        return eye.measure(self.images,[{}],{'rim':{}})

    def test_no_last_tip_on_unknown_or_closed(self):
        with patch.object(eye.metal,'estimate',return_value=dict(self.shape,jaw='closed',width=27)), \
             patch.object(eye.wall,'observe') as surface:
            row = self.measure()
            self.assertFalse(row['observed'])
            self.assertTrue(all(row[k] is None for k in ('tip_m','rough_m','edge_m')))
            surface.assert_not_called()
        with patch.object(eye.metal,'estimate',return_value=self.shape), \
             patch.object(eye.wall,'observe',return_value=dict(observed=False)):
            row = self.measure()
            self.assertFalse(row['observed'])
            self.assertEqual(row['rough_m'],self.point)
            self.assertIsNone(row['tip_m'])
        with self.assertRaises(ValueError):
            self.measure()

    def test_same_shutter_and_reject_invalid(self):
        with patch.object(eye.metal,'estimate',return_value=self.shape) as coarse, \
             patch.object(eye.wall,'observe',return_value=self.detail) as wall:
            self.assertEqual(self.measure()['tip_m'],self.detail['tip_m'])
            for i in range(3):
                self.assertIs(coarse.call_args.args[i],wall.call_args.args[i])
                self.assertIs(coarse.call_args.args[i].data,self.images[i])
            for bad in (dict(width=9),dict(width=22),dict(samples=219),dict(jaw='unknown')):
                coarse.return_value = dict(self.shape,**bad)
                with self.assertRaises(ValueError):
                    self.measure()
            coarse.return_value = self.shape
            for bad in (dict(rough_m=[0.,0.,.12]),dict(tip_m=[0.,0.,float('nan')]),
                        dict(tip_m=[0.,0.,.18]),dict(edge_m=[0.,.12])):
                wall.return_value = dict(self.detail,**bad)
                with self.assertRaises(ValueError):
                    self.measure()
            self.images[1].flags.writeable = True
            with self.assertRaises(ValueError):
                self.measure()

    def test_accuracy_and_rejection_gates(self):
        clean = dict(ms=200.,correct=True,negatives=3)
        rows = [dict(clean,jaw='open',tip_mm=.04999,coarse_mm=.40,match=True) for _ in range(32)]
        rows += [dict(clean,jaw='closed',withheld=True) for _ in range(126)]
        self.assertTrue(summary(rows)['passed'])
        for i,bad in [(0,dict(tip_mm=.05)),(1,dict(coarse_mm=.40001)),(1,dict(match=False)),
                      (7,dict(negatives=0)),(128,dict(correct=False)),(120,dict(withheld=False)),
                      (72,dict(ms=200.001))]:
            altered = deepcopy(rows)
            altered[i].update(bad)
            self.assertFalse(summary(altered)['passed'])
        with self.assertRaises(ValueError):
            summary(rows[:-1])

    def test_archive_binding(self):
        folder = replay.HOME/replay.ID
        start,lock,score,report = [read(folder/(name+'.json')) for name in ('start','lock','scores','summary')]
        self.assertEqual(lock['start'],sha(folder/'start.json'))
        self.assertEqual(report['lock'],sha(folder/'lock.json'))
        self.assertEqual(report['scores'],sha(folder/'scores.json'))
        self.assertEqual(start['shape'],list(window.SHAPE))
        self.assertEqual([(n,k) for n,keys in start['slots'].items() for k in keys],
                         [(r['slot'],r['key']) for r in score])
        for k,v in start['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        for k,v in summary(score).items():
            self.assertEqual(report[k],v)
        self.assertFalse(report['authority'] or report['qualification'] or report['near_openings'])


if __name__=='__main__':
    unittest.main()
