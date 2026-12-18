"""A missing cue or an inconsistent channel must not supply evidence of shared motion."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_direct_contours as exp

m = exp.optical


class DualContours(unittest.TestCase):
    def test_conflicting_cues(self):
        scores = np.zeros((2*m.S+1,)*2)
        scores[m.S,m.S+12] = .9
        scores[m.S,m.S] = .1
        self.assertTrue(m.witness(m.peak(scores,scores),3.))
        stationary = scores.copy()
        stationary[m.S,m.S+12] = .4
        stationary[m.S,m.S] = .7
        peak = m.peak(scores,stationary)
        self.assertEqual(peak['uv'],[12,0])
        self.assertFalse(m.witness(peak,3.))
        self.assertIsNone(m.peak(scores,None))
        blank = np.zeros((2,225,225))
        self.assertIsNone(m.similarity(blank,blank))

    def test_ambiguous_static_candidate(self):
        t = dict(uv=[0,0],stock=dict(best=[0,0]),jaw=dict(best=[16,0]))
        self.assertFalse(m.witness(t,3.))
        t['jaw']['best'] = [0,0]
        self.assertTrue(m.witness(t,3.))

    def test_sealed_channel_controls(self):
        p = exp.HOME/exp.ID
        self.assertEqual(exp.sha(p/'summary.json'),'d2de9d74740ca2a4be89b505329d6126e3f246dd173fdf5aac435213e30cd40a')
        self.assertEqual(exp.read(p/'start.json'),exp.plan())
        self.assertEqual(exp.read(p/'lock.json')['start'],exp.sha(p/'start.json'))
        rows = exp.read(p/'scores.json')
        s = exp.read(p/'summary.json')
        self.assertEqual(s,dict(exp.summarize(rows),scores=exp.sha(p/'scores.json'),lock=exp.sha(p/'lock.json')))
        self.assertEqual((s['n'],s['swaps']),(12,24))
        self.assertFalse(s['authority'] or s['qualification'])
        group = s['classes']['would_pull']
        self.assertEqual(group['jaw_only']['fused']['actions']['would_pull'],2)
        self.assertEqual(group['jaw_only']['checked']['actions'],dict(missing=8))
        self.assertEqual(group['real']['checked']['actions'],dict(missing=5,would_pull=1,overstretch_veto=2))
        self.assertTrue(all(v[k][method]['truth'] is None for row in rows.values() for v in row.values()
                            for k in ('jaw_only','stock_only') for method in exp.METHODS))
