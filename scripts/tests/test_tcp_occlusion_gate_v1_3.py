"""Separation, support boundaries and swap symmetry of the signed v1.3 gate."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vision'))
from tcp_occlusion_gate_v1_3 import gate


class DualMasks(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((49,49,3),np.uint8)
        self.z = np.zeros((49,49))
        self.a = np.zeros_like(self.z,bool)
        self.a[2:6,2:12] = True
        self.v = np.zeros_like(self.a)
        self.v[2,2:12] = True
        self.rz = np.where(self.a,.10,np.inf)
        self.z[self.a] = .08
        self.z[self.v] = .10
        self.tcp = np.array([0.,0.,.125])
        self.tips = np.array([[.015,0.,.125],[-.015,0.,.125]])

    def check(self,rank=7):
        return gate(self.rgb,self.z,[49,49,100.,.3],self.tcp,self.tips,self.v,self.a,self.rz,rank=rank)

    def test_hidden_drum_is_amodal_not_depth_support(self):
        self.assertEqual(self.check(),'ok')
        self.v[2,2] = False
        self.assertEqual(self.check(),'visible_fraction')
        self.v[:] = self.a
        self.assertEqual(self.check(),'surface_median_bias')
        self.a[:]=False
        self.assertEqual(self.check(),'silhouette_iou')

    def test_precision_support_and_rank_independent(self):
        self.v[0,:5] = True
        self.assertEqual(self.check(),'visible_precision')
        self.v[0,4] = False
        self.assertEqual(self.check(),'ok')
        self.z[2,2] = 0.
        self.assertEqual(self.check(),'surface_support_lt10')
        self.assertEqual(self.check(6),'rank_deficient')

    def test_symmetric_supported_tips(self):
        self.z[24,12] = .120
        for order in (self.tips.copy(),self.tips[::-1].copy()):
            self.tips = order
            self.z[24,36] = 0
            self.assertEqual(self.check(),'blade_tip_foreground')
            self.z[24,36] = .125
            self.assertEqual(self.check(),'ok')
            self.z[24,36] = .120
            self.assertEqual(self.check(),'blade_tip_foreground')
        self.z[24,12] = self.z[24,36] = 0
        self.assertEqual(self.check(),'ok')

    def test_tip_native_three_patch_and_tcp_nine_patch(self):
        self.tips[0] = [(24-1)*.125/100,0,.125]
        self.z[24,0] = .12
        self.assertEqual(self.check(),'blade_tip_foreground')
        self.z[24,27] = .12
        self.assertEqual(self.check(),'ring_foreground')
        self.rgb[24,24] = 241
        self.assertEqual(self.check(),'specular_empty_centre')
        self.z[24,24] = .12
        self.assertEqual(self.check(),'central_foreground')
