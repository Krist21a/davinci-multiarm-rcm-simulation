"""Optical parallax bounds are conditional estimates and never movement permissions."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_post_view_cone as cone
from phase4_post_view_cone import optic,HOME,read,sha,ROOT


class PostViewTests(unittest.TestCase):
    def records(self,module,pin):
        folder = HOME/module.ID
        summary = read(folder/'summary.json')
        self.assertEqual(sha(folder/'summary.json'),pin)
        self.assertEqual(summary['lock'],sha(folder/'lock.json'))
        self.assertEqual(summary['scores'],sha(folder/'scores.json'))
        self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
        for path,digest in read(folder/'start.json')['inputs'].items():
            self.assertEqual(sha(ROOT/path),digest)
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['independent_trials'])
        return read(folder/'scores.json'),summary

    def test_pixel_footprint_includes_half_pixel_and_corners(self):
        cells = np.array([[10,10],[15,12]])
        self.assertEqual(optic.gap([10.5,10.5],cells),0.)
        self.assertEqual(optic.gap([11.2,10],cells),11.2-10.5)
        self.assertAlmostEqual(optic.gap([14.,11.],cells),np.sqrt(.5))

    def test_rotation_without_translation_cannot_reveal_a_source_ray(self):
        q = np.array([681.5,201.1])
        p = optic.shifted(q,.13,.128,np.zeros((1,3)))
        np.testing.assert_allclose(p[0],q,rtol=0.,atol=1.e-10)
        self.assertEqual(optic.bound(q,.13,.128,0.),0.)

    def test_continuous_bound_also_holds_between_sampled_directions(self):
        c,rotation,limit = optic.directions()
        self.assertEqual(rotation.shape,(72,3,3))
        self.assertGreater(limit,np.linalg.norm(c,axis=1).max())
        rig,home = optic.calibration()
        m = optic.model
        R,t = m.pose(m.HOME,rig,home)
        theta = np.deg2rad(np.arange(2.5,360.,5.))
        targets = np.array(m.HOME[:2])+m.ANGLE*np.column_stack((np.cos(theta),np.sin(theta)))
        between = np.array([(m.pose([*q,m.HOME[2]],rig,home)[1]-t)@R for q in targets])
        for q in (np.array([681.5,201.]),np.array([105.,993.])):
            uv = optic.shifted(q,.13,.128,between)
            self.assertLess(np.linalg.norm(uv-q,axis=1).max(),optic.bound(q,.13,.128,limit))

    def test_common_direction_requires_intersection(self):
        def row(ids):
            return dict(label='wall',possible=dict(hits=ids,excluded=False,limit=1.),node_motion_px=0.)
        a,b,c = row([1,2]),row([3]),row([2,4])
        x = cone.stats([[a,b],[a,c]],'possible')
        self.assertEqual(x['sampled_hit'],4)
        self.assertEqual(x['gained'],1)

    def test_archived_cone_bound_and_deeper_sensitivity(self):
        data,s = self.records(cone,'273a51c85dcf81308ff1b1315baba5a77f062f0409f0f015c02eab0a2f016c84')
        self.assertEqual(s,dict(cone.summarize(data),lock=s['lock'],scores=s['scores']))
        v = s['groups']['reserved']['sources']['both']
        self.assertEqual([v['possible'][k] for k in ('missing','excluded','gained')],[4,4,0])
        self.assertEqual([v['far'][k] for k in ('missing','sampled_hit','gained')],[4,4,0])
        self.assertEqual(s['groups']['symmetric']['sources']['both']['possible']['gained'],2)
        first = next(iter(data[cone.study.ID].values()))['third_post']['anchors']['loaded'][0]
        first['possible']['hits'] = [1]
        with self.assertRaises(ValueError):
            cone.summarize(data)
