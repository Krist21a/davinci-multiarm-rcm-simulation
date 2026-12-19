"""No row deletion, motion damping or authority from a local width."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn','build')]
import phase4_symmetric_contour_screen as trial
from phase4_symmetric_contour_screen import original,eye,read,sha,ROOT,HOME


class NativeContours(unittest.TestCase):
    def test_keeps_measured_shift_on_native_image(self):
        x = np.array([.012,.006,.13])
        axis = np.array([1.,0.,0.])
        for mm in (-.1,0.,.1):
            y = x+axis*(.001*mm+.000015)
            a,b = eye.align(x,y,mm,axis)
            expected = eye.project(x+axis*(.001*mm))-eye.project(x)
            np.testing.assert_allclose(b-a,expected,rtol=0.,atol=1.e-10)
            np.testing.assert_allclose(a-eye.project(x),eye.project(y)-b,rtol=0.,atol=1.e-10)
        self.assertIsNone(eye.align(x,x+axis*.002,0.,axis))
        with self.assertRaises(ValueError):
            eye.align(x,y,float('nan'),axis)

    def test_missing_native_depth_blocks_whole_pair(self):
        x = np.broadcast_to([0.,0.,.13],(4,4,3)).copy()
        x[:,0,0] = np.arange(4)*.001
        x[:,2,0] = x[:,0,0]+.011
        u = np.array([1.,0.,0.])
        with patch.object(eye.local,'lift',return_value=None):
            self.assertIsNone(eye.projected([],[],x,x,[5,6,7],[0.,0.],u))
        # A repeated ray is not a second, independent row.
        x[2] = x[1]
        with patch.object(eye.local,'lift',return_value=np.array([.005,0.,.13])):
            self.assertIsNone(eye.projected([],[],x,x,[5,6,7],[0.,0.],u))

    def test_both_scales_both_columns_and_all_references(self):
        first = next(iter(read(HOME/trial.ID/'scores.json').values()))['result']
        self.assertTrue(eye.verdict(first)['registered'])
        for tag in first['comparisons']:
            for col in (0,1):
                for j,scale in enumerate(eye.SCALES):
                    x = deepcopy(first)
                    x['comparisons'][tag]['matches'][col][j]['mm'] = None
                    self.assertFalse(eye.verdict(x)['registered'])
                    x = deepcopy(first)
                    x['comparisons'][tag]['tests'][scale]['relative'] = None
                    self.assertFalse(eye.verdict(x)['registered'])
                    x = deepcopy(first)
                    x['comparisons'][tag]['tests'][scale]['loaded']['action'] = 'overstretch_veto'
                    self.assertFalse(eye.verdict(x)['registered'])
        self.assertFalse(eye.verdict(dict(first,outer=None))['registered'])
        self.assertFalse(eye.verdict(dict(first,rows=[5,6]))['registered'])

    def test_frozen_scores_and_negative_set(self):
        for mod,pin,opened in ((original,trial.PIN,1),
                (trial,'2e61fa6f330591d81f86a73367b4c337c450919434de7458721c1de69684695b',2)):
            p = HOME/mod.ID
            self.assertEqual(sha(p/'summary.json'),pin)
            self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
            for k,v in read(p/'start.json')['inputs'].items():
                self.assertEqual(sha(ROOT/k),v,k)
            rows = read(p/'scores.json')
            report = mod.summarize(rows)
            self.assertEqual(read(p/'summary.json'),dict(report,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')))
            self.assertFalse(report['qualification'] or report['authority'] or report['independent_trials'])
            result = report['results']['registered']
            self.assertEqual(result['screen'],opened==2)
            self.assertEqual(result['open']['correct'],opened)
            self.assertEqual(result['guarded'],dict(n=12,moving=0,abnormal=0,correct=12))
            self.assertEqual(result['closed']['moving'],6)
            self.assertEqual(result['closed']['abnormal'],4)
            self.assertEqual(sum(x['eligible'] for x in rows.values()),14)
            next(iter(rows.values()))['result']['checks']['registered'] = False
            with self.assertRaises(ValueError):
                mod.summarize(rows)


if __name__=='__main__':
    unittest.main()
