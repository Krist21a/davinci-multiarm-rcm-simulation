"""Co-registered optical integration, signed landmark diagnostics and original refusal evidence."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('analysis','learn','task','vision')]
import phase4_coaxial_screen as camera
import phase4_wide_bias as geometry
import score_phase4_wide_bias as repair
import phase4_wide_attribution as analysis
from phase4_coaxial_screen import optics,load,sha


class Coaxial(unittest.TestCase):
    def test_support_and_energy(self):
        for width in optics.WIDTHS:
            op = optics.Response.build(width)
            for weights in (op.horizontal,op.vertical):
                n,m = weights.shape
                dense = weights.toarray()
                self.assertTrue((dense>=0).all())
                np.testing.assert_allclose(dense.sum(1),1.,atol=1.e-6)
                np.testing.assert_allclose(dense,dense[::-1,::-1],atol=1.e-7)
                centres = m*.5+(np.arange(n)+.5-n*.5)*optics.RATIO
                ray = np.arange(m)
                overlap = np.maximum(0,np.minimum(ray+1,centres[:,None]+width*.5*optics.RATIO)
                                     -np.maximum(ray,centres[:,None]-width*.5*optics.RATIO))
                np.testing.assert_allclose(overlap/(width*optics.RATIO),dense,atol=1.e-7)
            with self.assertRaises(ValueError):
                optics.overlaps(1920,300,width)

    def test_rgb_only_preserves_outer_rays_and_source_depth(self):
        im = np.full((960,1280,3),55,np.uint8)
        narrow = np.zeros((1920,2560,3),np.uint8)
        narrow[:960,:,0] = 187
        narrow[:,1280:,2] = 234
        depth = np.full((960,1280),.12,np.float32)
        depth[480,640] = .21
        depth[479,639] = 0.
        frame = dict(K=[1280,960,optics.F0,.30]),im,depth,narrow
        lens = optics.Response.build(1.)
        (_,rgb,z),_ = camera.optical(frame,lens,.30)
        self.assertIs(z,depth)
        self.assertEqual(rgb[479,639].tolist(),[187,0,0])
        self.assertEqual(rgb[480,640].tolist(),[0,0,234])
        self.assertEqual(rgb[479,640].tolist(),[187,0,234])
        self.assertEqual(rgb[480,639].tolist(),[0,0,0])
        rgb[optics.WINDOW] = 55
        np.testing.assert_array_equal(im,rgb)
        (_,raw,limited),_ = camera.optical(frame,None,.15)
        self.assertIs(raw,im)
        self.assertAlmostEqual(z[480,640],.21)
        np.testing.assert_array_equal(limited,np.where(depth>.15,0.,depth))

    def test_pose_time_and_scale_are_required(self):
        view = dict(K=[1280,960,optics.F0,.30],R=np.eye(3),t=np.zeros(3))
        detail = dict(role='review',closed=True,stamp=3.,focal=optics.F1,cam_R=np.eye(3),cam_t=np.zeros(3))
        optics.aligned(view,3.,detail)
        for key,value in [('role','work'),('stamp',3.1),('focal',optics.F1+1.),('closed',False),
                          ('cam_R',-np.eye(3)),('cam_t',np.array([.0001,0,0]))]:
            with self.subTest(field=key),self.assertRaises(ValueError):
                optics.aligned(view,3.,dict(detail,**{key:value}))

    def test_registered_grid(self):
        folder = geometry.PREV
        reg,lock,summary = [load(folder/(name+'.json')) for name in ('registration','lock','summary')]
        self.assertEqual(sha(folder/'summary.json'),geometry.PROOF)
        self.assertEqual(sha(folder/'lock.json'),summary['lock'])
        self.assertEqual(sha(folder/'registration.json'),lock['registration'])
        for k,p in reg['sources'].items():
            self.assertEqual(sha(ROOT/k),p,k)
        expected = [camera.label(w,f) for w in camera.WIDTHS for f in camera.roll.RANGES]
        self.assertEqual(list(lock['files']),expected)
        self.assertEqual(list(summary['scores']),expected)
        self.assertFalse(summary['motion_authority'] or summary['passed'] or summary['primary'])
        self.assertEqual(sum(len(seq) for seq in reg['pairs'].values()),20)
        for key,s in summary['scores'].items():
            self.assertFalse(s['passed'])
            self.assertEqual((s['clean'],s['partial'],s['expired']),(0,0,0))
            self.assertLessEqual(s['max_ms'],200)
            self.assertLessEqual(s['refs'],int(key.endswith('range150.json')))


def synthetic():
    # A fronto-parallel 1 mm grid. Increasing material rows run downward in this camera.
    xyz = np.zeros((14,24,3))
    xyz[:,:,0] = (11.5-np.arange(24))*.001
    xyz[:,:,1] = (6-np.arange(14))[:,None]*.001
    xyz[:,:,2] = .13
    banks = xyz[:12:2,[9,14]]
    view = dict(t=[0,0,0],R=np.eye(3))
    obs = dict(banks=geometry.project(banks),lips=geometry.project(xyz[9,[11,12]]),
               visible=[True]*3,valid=[True]*6,lifted=banks.tolist(),reason=None,geometry_mm=9.)
    return xyz,view,obs


class Projection(unittest.TestCase):
    def test_distinguish_lips_and_bracketing_station_displacement(self):
        xyz,view,obs = synthetic()
        base = geometry.offsets(xyz,view,obs,9)
        for k in ('front','physical','stations','total','depth_adjustment'):
            self.assertAlmostEqual(base[k],0.)
        obs['lips'][:,1] -= base['pitch_px']*.75
        obs['banks'][4:, :,1] += base['pitch_px']*.25
        with self.assertRaises(ValueError):
            geometry.offsets(xyz,view,obs,9)
        obs['valid'][4] = False
        real = geometry.offsets(xyz,view,obs,9)
        self.assertFalse(real['bracket'])
        self.assertIsNone(real['depth_adjustment'])
        self.assertAlmostEqual(real['front'],-.75)
        self.assertAlmostEqual(real['stations'],-.25)
        self.assertAlmostEqual(real['total'],-1.)

    def test_exact_interpolation_uses_observed_segment_and_rejects_bad_readback(self):
        xyz,view,obs = synthetic()
        obs.update(lips=geometry.project(xyz[7,[11,12]]),geometry_mm=7.)
        result = analysis.explain(xyz,view,obs,9,7.)
        self.assertEqual(result['segment'],[6,8])
        self.assertAlmostEqual(result['front'],-2.)
        self.assertAlmostEqual(result['total'],-2.)
        with self.assertRaises(ValueError):
            analysis.explain(xyz,view,obs,9,7.005)
        with self.assertRaises(ValueError):
            analysis.explain(xyz,view,dict(obs,valid=[False]*6),9,7.)
        with self.assertRaises(ValueError):
            analysis.explain(xyz,view,dict(obs,geometry_mm=8.),9,8.)

    def test_station_projection_bindings_and_diagnostics(self):
        d = analysis.ORIGINAL
        reg,lock,fix,end,summary = (load(d/(p+'.json')) for p in ('registration','lock','score_start',
                                                                  'score_finish','summary'))
        self.assertEqual(sha(d/'summary.json'),analysis.CTX)
        self.assertEqual(sha(d/'summary.json'),end['summary'])
        self.assertEqual(sha(d/'registration.json'),lock['registration'])
        self.assertEqual(sha(d/'lock.json'),repair.LOCK)
        self.assertEqual(repair.LOCK,summary['lock'])
        self.assertEqual(fix['source'],sha(Path(geometry.__file__)))
        self.assertEqual(fix['scorer'],sha(Path(repair.__file__)))
        self.assertEqual(end['start'],sha(d/'score_start.json'))
        self.assertEqual(sha(d/'offsets.json'),summary['offsets'])
        self.assertEqual(len(lock['files']),10)
        for k,p in reg['sources'].items():
            self.assertEqual(sha(ROOT/k),p,k)
        rows = load(d/'offsets.json')
        self.assertEqual(geometry.summary(rows),summary['results'])
        self.assertFalse(summary['motion_authority'] or summary['qualification'])
        native = summary['results']['native']
        self.assertEqual(native['first'],dict(missing_entry_stations=9,centerline=21,intact=6))
        for r in ('7','9'):
            self.assertEqual(native['stages'][r]['all']['negative'],36)
        with self.assertRaises(ValueError):
            geometry.summary(rows[:-1])
        invalid = deepcopy(rows)
        invalid[0]['measures'][0]['stage'] = 5
        with self.assertRaises(ValueError):
            geometry.summary(invalid)

    def test_both_real_undercounts_and_tilt_are_preserved(self):
        d = ROOT/'validation/task/phase4_wide_attribution_v1'
        reg,lock,summary = [load(d/(key+'.json')) for key in ('start','lock','summary')]
        self.assertEqual(sha(d/'summary.json'),'291cfbdb867f7821d8d08bee9a824ec0f6539257e08bb9be6cf3a00be54d6604')
        self.assertEqual(sha(d/'lock.json'),summary['lock'])
        self.assertEqual(sha(d/'start.json'),lock['start'])
        self.assertEqual(sha(Path(analysis.__file__)),reg['source'])
        self.assertEqual(sha(analysis.RANGE/'summary.json'),reg['range'])
        self.assertEqual(sha(analysis.TILT/'summary.json'),reg['tilt'])
        self.assertEqual(sha(analysis.ORIGINAL/'summary.json'),reg['coordinates'])
        self.assertFalse(summary['motion_authority'] or summary['online'])
        self.assertEqual(list(summary['millimetres']),['probe_1_0'])
        pair = summary['millimetres']['probe_1_0']
        for method,expected in [('mixed',7.414680653116741),('independent',7.6000333334684145)]:
            rows = pair[method]
            self.assertEqual([r['stage'] for r in rows],[3,5,7,9])
            self.assertAlmostEqual(rows[-1]['measured'],expected)
            self.assertEqual(rows[-1]['segment'],[6,8])
            self.assertEqual(rows[-1]['broken'],18)
            for r in rows:
                self.assertLess(abs(r['roundoff']),.0001)
                self.assertAlmostEqual(sum(r[k] for k in ('front','physical','stations','perspective','roundoff')),
                                       r['measured']-r['stage'])
        self.assertEqual(len(summary['comparison']),4)
        for q in summary['comparison'].values():
            self.assertFalse(q['tilted']['intact'] or q['original']['intact'])
            self.assertTrue(all(r['reason']=='missing_bilateral_entry_or_scale' for r in q['tilted']['rows']))


if __name__ == '__main__':
    unittest.main()
