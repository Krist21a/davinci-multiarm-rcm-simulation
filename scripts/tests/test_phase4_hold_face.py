"""Require both colour and actual depth and keep the original HD lane outputs intact."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_hold_face as experiment
from phase4_hold_face_worker import lift
from test_phase4_hold_local import verify


class FaceTest(unittest.TestCase):
    def test_photometric_depth(self):
        rgb = np.full((50,60,3),(220,105,126),np.uint8)
        z = np.full((50,60),.08)
        seen = np.ones((4,4),bool)
        xy = np.full((4,4,2),20.)
        def fake(mask,z,points,k,valid):
            return np.where(valid[...,None],np.array([.0,.0,.08]),np.nan)
        reader = SimpleNamespace(lift=fake,PAIRS=((1,22),(1,14),(9,22)),COLS=(1,9,14,22))
        def run():
            xyz,info = lift(reader,np.ones_like(z),(rgb,z),xy,None,seen)
            self.assertTrue(np.isfinite(xyz[:,[0,1,3]]).all())
            return info['by_column'][2]
        self.assertEqual(run(),4)
        seen[0,2] = False
        self.assertEqual(run(),3)
        z[20,20] = 0.
        self.assertEqual(run(),0)
        z[20,20] = .074
        self.assertEqual(run(),0)
        z[20,20] = .08
        rgb[20,20] = 0
        self.assertEqual(run(),0)

    def test_full_surface_history(self):
        rows,r = verify(self,experiment,'de932234a7cb97244a02917f1b7e6332ced887c6d2d474f6bb6c4d3366c9c1c3')
        self.assertTrue(r['endpoint'] and r['available'])
        self.assertEqual(r['first_stop'],dict(complete=34,interrupted=2))
        self.assertEqual(r['near_verified'],207)
        self.assertEqual(r['stages']['advanced']['actions'],dict(in_band=34))
        self.assertTrue(all(v['mismatches']==0 and v['max_ms']<=200. for v in r['stages'].values()))
        self.assertEqual(list(r['column14'].values()),[828,828,812,812,812])
        rows[experiment.NAMES[0]]['arrival']['depth'][0] = 0
        with self.assertRaises(ValueError):
            experiment.summarize(rows)


if __name__=='__main__':
    unittest.main()
