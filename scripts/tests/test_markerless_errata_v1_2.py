"""Numeric boundaries and signed sensor vetoes, without a simulator or production data."""
from pathlib import Path
import sys
import unittest

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SCRIPTS/'learn'))
sys.path.insert(0,str(SCRIPTS/'vision'))
from stage1_errata_v1_2 import conformal
from tcp_occlusion_gate_v1_2 import gate, surface


class Errata(unittest.TestCase):
    def test_exact_order(self):
        for n,k,r in ((0,1,None),(18,19,None),(19,19,18),(38,38,37),(39,38,37),(40,39,38)):
            d = conformal(reversed(range(n)))
            self.assertEqual((d['k'],d['radius_m']),(k,r))
        with self.assertRaises(ValueError):
            conformal([np.nan])

    def test_speckle_and_shift(self):
        z = np.full((5,5),.1)
        rz = z.copy()
        z.flat[::2] += .00075
        z.flat[1::2] -= .00075
        z.flat[0] = .1
        mask = np.ones(z.shape,bool)
        self.assertGreater(np.sqrt(np.mean((z-rz)**2)),.0005)
        self.assertTrue(surface(z,mask,rz,.3)['passed'])
        self.assertEqual(surface(z,mask,rz+.0008,.3)['reason'],'surface_median_bias')
        self.assertEqual(surface(z,np.eye(5,dtype=bool),rz,.3)['reason'],'surface_support_lt10')
        z = rz+(z-rz)*3
        self.assertEqual(surface(z,mask,rz,.3)['reason'],'surface_spread')

    def test_veto_priority_and_tips(self):
        rgb = np.zeros((33,33,3),np.uint8)
        z = np.zeros(rgb.shape[:2])
        rz = np.full_like(z,np.inf)
        rz[2:6,2:6] = z[2:6,2:6] = .1
        mask = np.isfinite(rz)
        tcp = np.array([0.,0.,.125])
        tips = np.array([[.012,0.,.125],[-.012,0.,.125]])
        def verdict(**kw):
            return gate(rgb,z,[33,33,100.,.3],tcp,tips,mask,rz,**dict(dict(rank=7,iou=.5),**kw))
        self.assertEqual(verdict(),'ok')
        self.assertEqual(verdict(rank=6),'rank_deficient')
        self.assertEqual(verdict(iou=.49),'silhouette_iou')
        z[16,6] = .12
        self.assertEqual(verdict(),'blade_tip_foreground')
        z[17,19] = .118
        self.assertEqual(verdict(),'ring_foreground')
        rgb[16,16] = 241
        self.assertEqual(verdict(),'specular_empty_centre')
        z[16,16] = .12
        self.assertEqual(verdict(),'central_foreground')
