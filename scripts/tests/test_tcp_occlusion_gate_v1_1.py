"""Boundary checks for the signed sensor-only change; the legacy patch is tested separately."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vision'))
from tcp_occlusion_gate_v1_1 import gate


class SignedPatch(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((25,25,3),np.uint8)
        self.d = np.zeros((25,25))
        self.mask = np.zeros((25,25),bool)
        self.mask[3:5,4:9] = True
        self.d[self.mask] = .1
        self.rz = np.where(self.mask,.1,np.inf)
        self.tcp = np.array([0.,0.,.125])
        self.tips = np.array([[.008,0.,.125],[-.008,0.,.125]])

    def check(self,**kw):
        return gate(self.rgb,self.d,(25,25,100.,.3),self.tcp,self.tips,self.mask,self.rz,
                    **{'full_rank':True,'iou':.50,**kw})

    def test_one_valid_central_pixel_can_veto(self):
        self.d[12,12] = .121
        self.assertEqual(self.check(),('occluded','central_foreground'))
        self.d[11,11] = .125
        self.assertEqual(self.check(),('clear','ok'))

    def test_empty_centre_requires_surface_and_specular_precedes_ring(self):
        self.d[10,12] = .121
        self.assertEqual(self.check(),('occluded','ring_foreground'))
        self.rgb[12,12] = 241
        self.assertEqual(self.check(),(None,'specular_empty_centre'))
        self.rgb[12,12] = 240
        self.d[10,12] = np.nan
        self.assertEqual(self.check(),('clear','ok'))
        self.d[3,4] = np.float32(.300002068)
        self.assertEqual(self.check(),(None,'surface_support_lt10'))

    def test_surface_rms_rank_and_iou_independent(self):
        self.assertEqual(self.check(full_rank=False),(None,'rank_deficient'))
        self.assertEqual(self.check(iou=.4999),(None,'silhouette_iou'))
        self.rz[self.mask] = .100501
        self.assertEqual(self.check(),(None,'surface_depth_rms'))

    def test_per_blade_veto_and_tcp_bounds(self):
        self.d[12,6] = .121
        self.assertEqual(self.check(),('occluded','blade_tip_foreground'))
        self.tcp[0] = np.nan
        self.assertEqual(self.check(),(None,'tcp_bounds'))
        self.tcp[:] = [.013,0.,.125]
        self.assertEqual(self.check(),(None,'tcp_bounds'))

    def test_native_border_not_crop_border(self):
        crop = np.s_[2:-2,2:-2]
        orig = gate(self.rgb,self.d,(25,25,100.,.3),self.tcp,self.tips,self.mask[crop],self.rz[crop],
                    full_rank=True,iou=.5,surface_crop=crop)
        self.assertEqual(orig,('clear','ok'))
