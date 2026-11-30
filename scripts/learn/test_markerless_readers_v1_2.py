"""Reader corner cases in the learning environment, including negative controls."""
import unittest

import numpy as np
import torch

import s1b_reader_v3_1 as b
from markerless_tool_pose_v3 import estimate
from stage1_errata_v1_2 import local_peaks


class Reader(unittest.TestCase):
    def test_aperture_components_stereo_and_focal_scaling(self):
        mask = np.zeros((80,80),np.uint8)
        mask[8:60,15:34] = 2
        mask[8:60,47:60] = 3
        mask[34:48,34:47] = 5
        mask[37:39,35:39] = 1
        mask[37:39,42:46] = 1
        mask[0:7,0:10] = 1
        heat = torch.full((1,3,80,80),-1.)
        for i,x in enumerate([35,45,40]):
            heat[0,i,37,x] = 1
        pred = dict(heat=heat,visibility=torch.ones((1,3)))
        z = np.where((mask==2)|(mask==3),.1,0.)
        k = np.array([914.4,914.4,39.5,39.5])
        self.assertIsNone(b.aperture(pred,mask,z,k)[1])
        z[37,44] = .101
        self.assertEqual(b.aperture(pred,mask,z,k)[1],'flush_or_foreground_veto')
        mask[mask==3] = 5
        self.assertIsNotNone(b.aperture(pred,mask,None,k)[1])

    def test_last_segment_and_bridge(self):
        centres = np.array([[0,0],[3,0],[6,0],[9,0],[9.95,0]])
        keep,valid = np.ones(5,bool),np.ones(4,bool)
        def get(x,y=0):
            return b.locate(np.array([x,y]),centres,keep,valid,(0,3,6,9,10),1)
        self.assertAlmostEqual(get(9.475)[2],.0095)
        self.assertTrue(get(12)[1])
        self.assertIsNone(get(13))
        self.assertIsNone(get(12,4))
        keep[2] = False
        self.assertEqual(get(6)[3:],(1,3))
        valid[1] = False
        self.assertIsNone(get(6))

    def test_subpixel_boundaries(self):
        x = torch.full((3,9,9),-25.)
        x[0,4,4:6] = 0
        x[1,0:2,0] = 0
        x[2,4,2] = 3
        x[2,4,7] = 2.9
        xy = local_peaks(x)
        np.testing.assert_allclose(xy,[[4.5,4],[0,.5],[2,4]],atol=1e-5)

    def test_stream_separation(self):
        for params in ({},dict(rgbd=(),prior=())):
            with self.assertRaises(ValueError):
                estimate(None,None,None,None,None,**params)
