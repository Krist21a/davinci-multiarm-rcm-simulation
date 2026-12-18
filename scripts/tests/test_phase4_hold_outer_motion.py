"""Distinguish an image match from an independently confirmed, actionable span."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('vision','analysis','task','tests','learn')]
from importlib.util import module_from_spec,spec_from_file_location

# The standalone scorer and the optical feature module occupy separate namespaces.
spec = spec_from_file_location('outer_motion_audit',Path(__file__).resolve().parents[1]/
                               'analysis/phase4_hold_outer_motion.py')
exp = module_from_spec(spec)
spec.loader.exec_module(exp)
optical = exp.motion


class OuterMotion(unittest.TestCase):
    def test_integer_alignment_and_no_edge_wrap(self):
        rng = np.random.default_rng(88)
        z = rng.uniform(.1,.2,(110,110))
        rgb = rng.integers(0,255,(110,110,3),dtype=np.uint8)
        shifted = optical.align((rgb,z),[6,-4])
        np.testing.assert_array_equal(shifted[0][4:,:-6],rgb[:-4,6:])
        self.assertFalse(shifted[1][:4].any() or shifted[1][:,-6:].any())
        with self.assertRaisesRegex(ValueError,'displacement'):
            optical.align((rgb,z),[optical.RADIUS,0])
        match = optical.match(shifted[1],z,55,55)
        self.assertEqual(optical.peak(match)['shift'],[6,-4])
        self.assertIsNone(optical.peak(np.ones_like(match)))
        self.assertIsNone(optical.peak(optical.match(np.ones_like(z),z,55,55)))

    def test_return_outer_point_to_original_ray(self):
        k = np.array([100.,100.,50.,50.])
        stations = np.zeros((4,4,3))
        stations[:,:,2] = .1
        record = dict(facts={},points=[],current=dict(facts=dict(xyz=stations.tolist())))
        depth = np.full((100,100),.1)
        def combine():
            out = optical.combine(record,record,(None,depth),[6,-4],k)
            return np.asarray(out['facts']['xyz'])
        xyz = combine()
        np.testing.assert_allclose(xyz[:,0,:2],np.tile([-.006,.004],(4,1)))
        np.testing.assert_array_equal(xyz[:,1:],stations[:,1:])
        depth[46,56] = 0.
        self.assertFalse(combine()[:,0].any())

    def test_no_unverified_recovery(self):
        p = exp.HOME/exp.ID
        self.assertEqual(exp.sha(p/'summary.json'),'23d30e33a4d8d27c67ac33e9f13d8e2500a92be39497f4cdc1fed577c6318439')
        self.assertEqual(exp.read(p/'start.json'),exp.plan())
        self.assertEqual(exp.read(p/'lock.json')['start'],exp.sha(p/'start.json'))
        rows = exp.read(p/'scores.json')
        s = exp.read(p/'summary.json')
        self.assertEqual(s,dict(exp.summarize(rows),scores=exp.sha(p/'scores.json'),lock=exp.sha(p/'lock.json')))
        self.assertEqual((s['episodes'],s['n']),(8,14))
        self.assertFalse(s['authority'] or s['qualification'])
        for key in exp.METHODS:
            self.assertEqual(s['classes']['in_band'][key]['correct'],12)
            self.assertEqual(s['classes']['would_pull'][key]['correct'],0)
        self.assertEqual(s['classes']['would_pull']['registered']['actions'],dict(missing=1,no_registration=1))
        for i in (1,3):
            r = rows[exp.CURRENT+'/probe_'+str(i)+'_0']['recovery_0']
            self.assertGreater(r['material_mm'],1.5)
            self.assertEqual(sum(r['current_face']),1)
            self.assertEqual(r['filters']['native']['depth'][::2],[0,4])
