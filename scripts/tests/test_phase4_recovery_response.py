"""Response diagnostics use only completed bilateral prefixes and no extrapolated positions."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_recovery_response as exp


class ResponseTest(unittest.TestCase):
    def test_bounded_gain_and_prefix(self):
        self.assertAlmostEqual(exp.requests(.4,(1.,.6))['secant'],.4)
        self.assertAlmostEqual(exp.requests(.4,(.41,.6))['secant'],.6)
        self.assertEqual(exp.prefix([0.,.05,.1],.09),1)
        self.assertEqual(exp.prefix([0.,.05,.1],.1),2)
        for xs,t in (([0.,.05,.1],.11),([0.,.05,.04],.03),([.05,.1],.05)):
            with self.assertRaises(ValueError):
                exp.prefix(xs,t)
        with self.assertRaises(ValueError):
            exp.requests(.1,None)

    def test_either_local_span_can_hide_global_slack(self):
        a = np.zeros((14,24,3))
        a[:,:,0] = np.arange(24)*.001
        b = a.copy()
        b[:,1,0] += .00008
        b[:,22,0] -= .00008
        v = exp.spans(a,b)
        self.assertEqual(v['left']['action'],v['right']['action'])
        self.assertEqual(v['left']['action'],'in_band')
        self.assertEqual(v['outer']['action'],'would_pull')
        self.assertFalse(v['neutral'])

    def test_sealed_response(self):
        p = exp.HOME/exp.ID
        self.assertEqual(exp.sha(p/'summary.json'),'183d1002ab8cea537c153af5f87c83c3d5ad0e71734076f05783b2d3239fe24a')
        self.assertEqual(exp.read(p/'start.json'),exp.plan())
        self.assertEqual(exp.read(p/'lock.json')['start'],exp.sha(p/'start.json'))
        s = exp.read(p/'summary.json')
        rows = exp.read(p/'scores.json')
        self.assertEqual(s,dict(exp.summarize(rows),scores=exp.sha(p/'scores.json'),lock=exp.sha(p/'lock.json')))
        self.assertEqual((s['observations'],s['updates'],s['final']),(11,6,2))
        self.assertFalse(s['new_motion'] or s['qualification'])
        self.assertEqual([s['methods'][k]['neutral'] for k in exp.MODES],[2,1,1])
        for slot in ('probe_1_0','probe_3_0'):
            values = rows[slot]['recovery_2']['neutral_readbacks_mm']
            np.testing.assert_allclose(values,np.array([7.,8.,9.])/30.)
