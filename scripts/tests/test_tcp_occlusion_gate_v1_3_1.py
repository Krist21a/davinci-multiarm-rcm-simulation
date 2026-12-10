"""D.1 changes only a missing depth measurement's membership in the tip denominator."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vision'))
from tcp_occlusion_gate_v1_3_1 import gate


class InBoundsTips(unittest.TestCase):
    def setUp(self):
        self.z = np.zeros((49,49))
        self.rgb = np.zeros((49,49,3),np.uint8)
        self.mask = np.zeros_like(self.z,bool)
        self.mask[2:4,3:11] = True
        self.z[self.mask] = .1
        self.rz = np.where(self.mask,.1,np.inf)
        self.tips = np.array([[.015,0.,.125],[-.015,0.,.125]])

    def decision(self):
        return gate(self.rgb,self.z,(49,49,100.,.3),np.array([0.,0.,.125]),self.tips,
                    self.mask,self.mask,self.rz,rank=7)

    def test_hole_is_not_a_foreground_measurement(self):
        self.z[24,12] = .12
        self.assertEqual(self.decision(),'ok')
        self.tips = self.tips[::-1].copy()
        self.assertEqual(self.decision(),'ok')
        self.z[24,36] = .12
        self.assertEqual(self.decision(),'blade_tip_foreground')

    def test_sole_in_bounds_tip_still_vetoes(self):
        self.tips[1,0] = -.1
        self.z[24,12] = .12
        self.assertEqual(self.decision(),'blade_tip_foreground')
        self.z[24,12] = 0.
        self.assertEqual(self.decision(),'ok')
        self.tips[0,0] = .1
        self.z[24,24] = .12
        self.assertEqual(self.decision(),'central_foreground')
