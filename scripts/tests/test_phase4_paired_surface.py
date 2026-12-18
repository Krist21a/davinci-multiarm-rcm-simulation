"""Preserve HD support, missingness and signed errors in post-park depth ablations."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_paired_surface as exp

depth = exp.optical


class PairedSurface(unittest.TestCase):
    def test_same_rays_and_overlap(self):
        rgb = np.full((91,91,3),[216,110,120],dtype=np.uint8)
        z = np.full((91,91),.120)
        k = np.array([915.,915.,45.,45.])
        a = np.zeros((4,4,3))
        a[:,0] = [.0002,0.,.122]
        a[:,2] = [-.0004,.0001,.122]
        cropped = rgb.copy()
        cropped[:,:40] = 0
        r = depth.measure(((rgb,z),(cropped,z+.001)),a,a,[4,5,6],k)
        for k,v in r.items():
            sample = v['4/0']
            self.assertLess(sample['overlap'],sample['pixels'][0])
            self.assertEqual(sample['shared']['phases'],4)
            self.assertAlmostEqual(sample['shared']['range_mm'],0.)
            x,y = depth.replace(a,a,[4,5,6],v,'shared',(0,))
            self.assertTrue(np.allclose(x[:3,0],a[:3,0]*(.120/.122)))
            self.assertTrue(np.allclose(y[:3,0],a[:3,0]*(.121/.122)))
            self.assertTrue(np.array_equal(x[:,1:],a[:,1:]))
            self.assertTrue(np.array_equal(y[-1],a[-1]))

    def test_changed_visibility_is_not_imputed(self):
        k = np.array([915.,915.,45.,45.])
        a = np.zeros((4,4,3))
        a[:,:,2] = .120
        rgb = np.full((91,91,3),[216,110,120],dtype=np.uint8)
        z = np.full((91,91),.120)
        occluded = z.copy()
        occluded[45,45] = 0.
        r = depth.measure(((rgb,z),(rgb,occluded)),a,a,[4,5,7],k)
        self.assertIsNone(depth.replace(a,a,[4,5,7],r['1'],'native',(0,2)))
        with self.assertRaises(ValueError):
            depth.measure(((rgb,z),(rgb,z)),a,a,[4,5,5],k)
        a[0,0] = 0.
        with self.assertRaises(ValueError):
            depth.measure(((rgb,z),(rgb,z)),a,a,[4,5,7],k)

    def test_harm_is_counted_even_if_totals_improve(self):
        samples = [dict(expected='overstretch_veto',actual=-.16,values=dict(hd=['overstretch_veto',-.14],
                         variant=['in_band',-.11]))]
        s = exp.compare(samples,'variant')
        self.assertEqual((s['false_normal'],s['missed_veto'],s['new_risks']),(1,1,1))

    def test_sealed_results(self):
        p = exp.HOME/exp.ID
        self.assertEqual(exp.sha(p/'summary.json'),'fb188e5d8cf3881dfcee21c9a782e2f348de8cbf8de85897112a1381eed45444')
        self.assertEqual(exp.read(p/'start.json'),exp.plan())
        self.assertEqual(exp.read(p/'lock.json')['start'],exp.sha(p/'start.json'))
        s = exp.read(p/'summary.json')
        self.assertEqual(s,dict(exp.summarize(exp.read(p/'scores.json')),
            scores=exp.sha(p/'scores.json'),lock=exp.sha(p/'lock.json')))
        self.assertEqual(s['eligible'],[])
        self.assertEqual(s['observed']['hd']['correct'],15)
        self.assertEqual(s['observed']['shared_2_inner']['correct'],16)
        self.assertEqual((s['shifted']['hd']['missed_veto'],s['shifted']['shared_2_inner']['missed_veto']),(5,7))
        self.assertFalse(s['authority'] or s['qualification'])
