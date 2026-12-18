"""A material boundary provides the width. Metal cannot stand in for invisible stock."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_transverse_hold as exp

m = exp.optical


class TransverseTests(unittest.TestCase):
    def test_real_depth_and_component(self):
        a = np.zeros((4,4,3))
        a[:,:,2] = .13
        a[:,2,0] = .011
        b = a.copy()
        b[:,0,0] = .001
        b[:,2,2] += .006
        u = [1.,0.,0.]
        result = m.span(a,b,u)
        self.assertEqual(result['action'],'would_pull')
        self.assertAlmostEqual(result['e_out_mm'],1.)
        self.assertEqual(m.span(b,a,u)['action'],'overstretch_veto')
        self.assertEqual(exp.span(*[dict(facts=dict(xyz=x)) for x in (a,b)])['action'],'overstretch_veto')
        b[0,2,2] = 0.
        self.assertEqual(m.span(a,b,u)['rows'],[5,6,7])
        b[1,2,2] += .02
        self.assertEqual(m.span(a,b,u),m.missing())
        with self.assertRaises(ValueError):
            m.span(a,b,[.3,0.,0.])

    def test_independent_support(self):
        v = dict(usable=True,rows=[4,5,6],action='would_pull',e_out_mm=1.6)
        self.assertTrue(m.agrees(v,v,1.45,1.65))
        self.assertFalse(m.agrees(v,v,0.,1.6))
        self.assertFalse(m.agrees(v,v,1.6,0.))
        self.assertFalse(m.agrees(v,v,1.,1.6))
        self.assertFalse(m.agrees(v,dict(v,rows=[5,6,7]),1.5,1.5))
        self.assertFalse(m.agrees(v,dict(v,e_out_mm=1.4),1.5,1.5))
        self.assertFalse(m.agrees(m.missing(),v,1.5,1.5))

    def test_absent_or_unbound_corner(self):
        rgb,z = np.zeros((200,200,3),np.uint8),np.zeros((200,200))
        centre = np.array([80.,40.])
        self.assertIsNone(m.corner((rgb,z),centre))
        rgb[20:60,70:95] = [211,99,122]
        self.assertIsNone(m.corner((rgb,z),centre))
        z[:] = .13
        self.assertEqual(m.corner((rgb,z),centre)['uv'],[82.,21.5])
        self.assertIsNone(m.corner((rgb,z),[190,190]))
        rgb[120:160,70:95] = [211,99,122]
        self.assertIsNone(m.corner((rgb,z),centre))

    def test_sealed_exploration(self):
        p = exp.HOME/exp.ID
        self.assertEqual(exp.sha(p/'summary.json'),'e930cd9b487f6f1bb84512ac72a6f5f9a85e73e64ae8732949dd698944bc4e02')
        self.assertEqual(exp.read(p/'start.json'),exp.plan())
        self.assertEqual(exp.read(p/'lock.json')['start'],exp.sha(p/'start.json'))
        rows = exp.read(p/'scores.json')
        s = exp.read(p/'summary.json')
        self.assertEqual(s,dict(exp.summarize(rows),scores=exp.sha(p/'scores.json'),lock=exp.sha(p/'lock.json')))
        self.assertEqual((s['episodes'],s['n'],s['swaps']),(5,12,24))
        self.assertFalse(s['authority'] or s['qualification'])
        g = s['classes']['would_pull']
        self.assertEqual([g['real'][k]['correct'] for k in exp.METHODS],[3,5,8,8])
        self.assertEqual(g['reverse']['actions'],dict(overstretch_veto=8))
        for mode in ('jaw_only','stock_only'):
            self.assertEqual(g[mode]['guarded']['actions'],dict(missing=8))
        self.assertEqual(s['classes']['in_band']['real']['guarded']['correct'],4)
        self.assertTrue(all(v[k][method]['truth'] is None for row in rows.values() for v in row.values()
                            for k in ('jaw_only','stock_only') for method in exp.METHODS))
