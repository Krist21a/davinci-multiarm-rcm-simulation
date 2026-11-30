"""Amendment optics and geometric solver invariants on synthetic observations."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from markerless_tool_reader_v2 import pnp, project, shaft_uv
from markerless_stage1_supervision_v3 import SEAM_FACES, intact_mask
from s1b_reader_v3 import aperture, planes


class Optics(unittest.TestCase):
    def test_aperture_hole_never_overrides_one_flush_pixel_or_missing_lip(self):
        mask = np.zeros((40,40),np.uint8)
        mask[8:31,9:19],mask[8:31,21:30],mask[13:26,19:21] = 2,3,1
        z = np.where((mask==2)|(mask==3),.1,0.)
        heat = torch.full((1,3,40,40),-1.)
        for i,(x,y) in enumerate(((18,23),(21,23),(19,23))):
            heat[0,i,y,x] = 1
        pred = dict(heat=heat,visibility=torch.ones(1,3))
        self.assertIsNone(aperture(pred,mask,z)[1])
        z[mask==1] = .106
        z[24,19] = .101
        self.assertEqual(aperture(pred,mask,z)[1],'flush_or_foreground_veto')
        pred['visibility'][0,1] = -2.
        self.assertEqual(aperture(pred,mask,None)[1],'invisible_lips_or_apex')

    def test_observed_planes_no_fill_for_absent_bank(self):
        mask = np.zeros((48,48),np.uint8)
        mask[6:40,6:21],mask[6:40,24:42] = 2,3
        yy,xx = np.mgrid[:48,:48]
        z = 1/(10.+.02*xx-.01*yy)
        z[mask==3] = 0.
        k = np.array([100,100,23.5,23.5])
        xy = np.array([[[15.,18.],[29.,18.]]])
        pts = planes(mask,z,xy,k,np.array([True]))
        self.assertAlmostEqual(pts[0,0,2],z[18,15])
        self.assertTrue(np.isnan(pts[0,1]).all())

    def test_intact_face_is_not_background_or_hidden_label(self):
        ix,edges = SEAM_FACES[0]
        nodes = np.zeros((14*24,3))
        nodes[:,2] = .1
        nodes[list(ix),:2] = [[0.,0.],[.003,0.],[.001,.004]]
        cap = dict(label_nodes=nodes,cam_R=np.eye(3),cam_t=np.zeros(3),intrinsics=np.array([640,480,460,.3]),
                   label_tissue_alive=np.array([[*e,1] for e in edges]),depth=np.full((480,640),.1))
        prior = np.zeros((384,384),np.uint8)
        self.assertGreater((intact_mask(cap,'',prior)==5).sum(),0)
        prior[:] = 255
        self.assertFalse((intact_mask(cap,'',prior)==5).any())
        cap['label_tissue_alive'][:,2] = 0
        self.assertFalse((intact_mask(cap,'',prior*0)==5).any())

    def test_perspective_initialization_and_articulated_tangents(self):
        pts = np.array([[-.002,-.003,0.],[.001,0,.002],[.003,.004,-.001],[.001,.008,.001],[-.001,.002,.001]])
        R = Rotation.from_rotvec([.1,-.2,.12]).as_matrix()
        t = np.array([.003,-.001,.125])
        k = np.array([460.,460.,191.5,191.5])
        uv = project(pts@R.T+t,k)
        A,b = pnp(pts,uv,k,.125)
        self.assertLess(np.max(abs(project(pts@A.T+b,k)-uv)),.01)
        cad = {'T_PY':np.array([[0,1,0,.0091],[0,0,1,0],[1,0,0,0],[0,0,0,1.]])}
        base = shaft_uv(R,t,cad,k,0.,0.)
        self.assertTrue(np.isfinite(base).all())
        for yaw,pitch in ((.1,0.),(0.,.1)):
            self.assertGreater(np.linalg.norm(base-shaft_uv(R,t,cad,k,yaw,pitch)),.01)
