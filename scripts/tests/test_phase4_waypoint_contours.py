"""Native contour diagnostics may not use an occluding tool to manufacture a sheet track."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_waypoint_contours as exp

m = exp.optical


def synthetic(jaw=False):
    a = np.zeros((360,360,3),np.uint8)
    a[125:203,145:195] = (99,112,133) if jaw else (220,106,122)
    return a,np.full(a.shape[:2],.12,np.float32)


class SurfaceMotion(unittest.TestCase):
    def test_shift_and_reciprocity(self):
        a = synthetic()
        b = np.roll(a[0],(4,8),axis=(0,1)),a[1]
        p = np.array([170.,170.])
        t = m.track(a,b,p,'stock',3.)
        self.assertEqual(t['forward']['uv'],[8,4])
        self.assertEqual(t['backward']['uv'],[-8,-4])
        self.assertTrue(t['valid'])
        self.assertIsNone(m.track(a,b,p,'jaw',3.))
        self.assertIsNone(m.track(a,b,p*0.,'stock',3.))

    def test_tool_is_not_stock(self):
        a = synthetic(True)
        p = np.array([170.,170.])
        self.assertIsNotNone(m.track(a,a,p,'jaw',3.))
        self.assertIsNone(m.track(a,a,p,'stock',3.))
        self.assertIsNone(m.lift(a,p,np.array([500.,500.,170.,170.])))
        k = np.array([500.,500.,170.,170.])
        b = synthetic()
        np.testing.assert_allclose(m.lift(b,p,k),[0.,0.,.12])
        b[1][170,170] = 0.
        self.assertIsNone(m.lift(b,p,k))

    def test_unobserved_source_rows_cannot_move(self):
        origin = np.zeros((4,4,3))
        origin[:2,0,2] = .12
        a = synthetic()
        self.assertIsNone(m.sample(a,a,origin,origin[:,2],np.array([500.,500.,170.,170.]),3.))

    def test_no_large_motion_claim_after_tracking_loss(self):
        p = exp.HOME/exp.ID
        self.assertEqual(exp.sha(p/'summary.json'),'a858ff77732539978deaf553814422f2bb9c56bd8fb64f3d617ed5d0c4658628')
        self.assertEqual(exp.read(p/'start.json'),exp.plan())
        self.assertEqual(exp.read(p/'lock.json')['start'],exp.sha(p/'start.json'))
        rows = exp.read(p/'scores.json')
        s = exp.read(p/'summary.json')
        self.assertEqual(s,dict(exp.summarize(rows),scores=exp.sha(p/'scores.json'),lock=exp.sha(p/'lock.json')))
        self.assertEqual((s['episodes'],s['n']),(5,12))
        self.assertFalse(s['authority'] or s['qualification'])
        for k in exp.METHODS:
            self.assertEqual(s['classes']['in_band'][k]['correct'],4)
            self.assertEqual(s['classes']['would_pull'][k]['correct'],3)
        r = rows[exp.V8+'/probe_3_0']
        self.assertEqual([v['parked']['action'] for v in r.values()],['would_pull']*3+['missing']*3)
        self.assertLess(r['waypoint_5']['parked']['jaw_error_px'],1.)
        self.assertGreater(r['waypoint_5']['parked']['stock_error_px'],10.)
