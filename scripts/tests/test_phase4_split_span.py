"""Mechanical labels never replace a visual width."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','analysis','vision','learn')]
import phase4_split_span as diag
from phase4_split_span import HOME,SLOTS,read,sha


class SplitSpan(unittest.TestCase):
    def test_length_decomposition_handles_transverse_and_depth_change(self):
        a = np.zeros((14,24,3))
        a[:,:,0] = np.arange(24)*.001
        b = a.copy()
        b[:,1,0] += .00015
        b[:,14,0] -= .00007
        b[:,14,2] += .002
        result = diag.decompose(a,b)
        expected = 13.-np.hypot(12.78,2.)
        np.testing.assert_allclose(result['change'],expected)
        np.testing.assert_allclose(np.subtract(result['c1'],result['c14']),expected)
        np.testing.assert_allclose(result['c12'],0.)
        with self.assertRaises(ValueError):
            diag.decompose(np.zeros_like(a),np.zeros_like(a))

    def test_right_deficit_does_not_relabel_left_error(self):
        p = HOME/diag.ID
        self.assertEqual(sha(p/'summary.json'),'244ef463e093c05158958b339d8843868bcac2d466dbf46d47584182a94ee54f')
        self.assertEqual(read(p/'start.json'),diag.plan())
        rows = read(p/'scores.json')
        s = diag.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(s,protocol=sha(p/'start.json'),scores=sha(p/'scores.json')))
        current = s['batches'][diag.CURRENT]
        self.assertEqual((current['n'],current['distinct'],current['disagreement'],current['opposite']),(16,16,6,8))
        self.assertEqual((len(current['false']),current['false_right_and_outer'],current['missed']),(4,4,0))
        self.assertTrue(all(v['motion']==['quiet','inward'] for v in current['false']))
        self.assertFalse(s['authority'] or s['qualification'] or s['new_trials'])
        self.assertEqual(s['batches'][diag.SINGLE]['missed'],1)
        rows[diag.CURRENT][SLOTS[0]][0]['displacement']['c14'][1] += .1
        with self.assertRaises(ValueError):
            diag.summarize(rows)


if __name__=='__main__':
    unittest.main()
