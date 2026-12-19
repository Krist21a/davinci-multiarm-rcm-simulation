"""Optical controls for fixed-ray inner-depth diagnostics."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','analysis')]
import phase4_inner_surface_audit as study
from phase4_inner_surface_audit import eye,HOME,read,sha


class InnerSurface(unittest.TestCase):
    def test_quadratic_recovers_curvature_without_replacing_bad_depth(self):
        v,u = np.mgrid[-29:30,-29:30]
        points = np.column_stack((u.ravel(),v.ravel()))
        z = 1./(8.+.03*(points[:,0]/eye.R)**2+.02*(points[:,1]/eye.R)**2)
        z[7] += .01
        self.assertAlmostEqual(eye.quadratic(points,z),.125,11)
        self.assertGreater(.125-eye.local.station_depth(points,z),.00005)
        self.assertIsNone(eye.quadratic(np.zeros_like(points),z))
        self.assertIsNone(eye.quadratic(points[:10],z[:10]))
        z[9] = 0.
        self.assertIsNone(eye.quadratic(points,z))

    def test_disconnected_bank_wall_and_missing_centre(self):
        z = np.full((120,120),.125,np.float32)
        rgb = np.full((*z.shape,3),[220,110,124],np.uint8)
        frame = rgb,z,z>0.
        centre = np.array([60.,60.])
        # A wall separates the measured face from a second, closer face.
        rgb[:,65] = [155,60,72]
        z[:,66:] = .124
        uv,depth,_ = eye.sample(frame,centre)
        self.assertLess(uv[:,0].max(),4.)
        self.assertTrue((depth==.125).all())
        self.assertIsNone(eye.sample(frame,[65.,60.]))
        self.assertIsNone(eye.sample(frame,[0.,0.]))
        frame[2][60,60] = False
        self.assertIsNone(eye.sample(frame,centre))

    def test_midplane_lift_is_a_ray_intersection(self):
        z = np.full((128,128),.125,np.float32)
        frame = np.full((*z.shape,3),[220,110,124],np.uint8),z,z>0.
        ray = np.r_[(eye.K[2:]-[64.,64.])/eye.K[:2],1.]
        p = ray*.125
        shift = np.array([-.00015,.00020,.00010])
        for sample in eye.estimate(frame,p,shift):
            self.assertIsNotNone(sample)
            self.assertTrue(np.allclose(sample,ray*.1251,rtol=0,atol=1.e-12))
            self.assertTrue(np.allclose(eye.project(p),eye.project(sample)))
        self.assertEqual(tuple(eye.estimate(frame,p*.5,shift)),(None,None))
        x,y = np.rint(eye.project(p-shift)).astype(int)
        frame[2][y,x] = False
        self.assertEqual(tuple(eye.estimate(frame,p,shift)),(None,None))
        self.assertTrue(all(v is not None for v in eye.estimate(frame,p,np.zeros(3))))

    def test_removed_rows_do_not_improve_the_paired_denominator(self):
        a = dict(mm=-.15,dz_mm=[9.,.2,.3,.4],rows=[4,5,6,7])
        b = dict(mm=None,dz_mm=[None,.1,.4,None],rows=[5,6])
        record = dict(methods=dict(optical=a,plane=b),dz_mm=[0.]*4,reference=dict(mm=-.1))
        matched = study.paired([record],'plane')
        self.assertEqual(matched['axial'],dict(n=2,original=.25,new=.25))
        self.assertEqual(matched['chord'],dict(n=0,original=None,new=None))

    def test_recompute_and_reject_dropped_or_fabricated_samples(self):
        p = HOME/study.ID
        self.assertEqual(sha(p/'start.json'),'f6d5410d7af822004bacab71fc9b9e8fa290b7ba870697c20bc0502711c73947')
        self.assertEqual(sha(p/'lock.json'),'bace043df8acf2b55b66af901a554989c7495be88842b85a18d1176eedde6882')
        self.assertEqual(sha(p/'summary.json'),'d7ba618483491d30c8f3ad175e0d6006f12b6be4453cc748ed10b3be1f44e1fd')
        spec = study.plan()
        self.assertEqual(spec,read(p/'start.json'))
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        rows = read(p/'scores.json')
        s = study.summarize(rows,spec)
        self.assertEqual(dict(s,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')),read(p/'summary.json'))
        self.assertEqual((s['attempts'],s['reached'],s['n'],s['negatives']),(48,47,365,730))
        self.assertFalse(s['authority'] or s['new_trials'] or s['qualification'])
        for name,n in [('active',333),('terminal',32),('stops',7),('after_stops',3)]:
            self.assertEqual(s['sections'][name]['n'],n)
        self.assertEqual(s['sections']['active']['distinct'],147)
        self.assertEqual(s['sections']['active']['metrics']['recorded']['correct'],288)
        self.assertFalse(s['advances'] or s['eligible'])
        third = s['sections']['third']
        self.assertEqual((third['n'],third['distinct']),(42,11))
        self.assertEqual(third['metrics']['curved']['correct'],41)
        self.assertEqual(third['metrics']['curved']['shift_added'],36)
        self.assertEqual(third['paired']['middle_plane']['axial']['n'],163)
        self.assertEqual(s['sections']['after_stops']['metrics']['middle_curved']['correct'],2)
        first = next(iter(next(iter(rows.values())).values()))['frames']
        with self.assertRaisesRegex(ValueError,'missing observation'):
            self.drop(rows,first,spec)
        v = first[0]['methods']
        idx = 0
        v['optical'].update(rows=[],mm=None,mad=None,action='missing')
        v['optical']['dz_mm'][idx] = None
        v['curved']['dz_mm'][idx] = .1
        with self.assertRaisesRegex(ValueError,'invented point'):
            study.summarize(rows,spec)

    @staticmethod
    def drop(rows,frames,spec):
        end = frames.pop()
        try:
            study.summarize(rows,spec)
        finally:
            frames.append(end)
