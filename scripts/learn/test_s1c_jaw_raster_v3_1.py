"""Analytic acceptance checks against the exact native kernel sealed in the alignment registration."""
import unittest

import numpy as np

from markerless_tool_pose_v3_1 import Reader
from raster_v3_1 import kernel


class JawRaster(unittest.TestCase):
    @staticmethod
    def plane(fx,fy,scale,factor):
        xy = np.array([[0.,0.],[8.,0.],[0.,8.]])*scale
        uvz = np.column_stack((xy,10.+(xy[:,0]*fx+xy[:,1]*fy)/scale))
        out = np.full((20,20),np.inf)
        kernel()(uvz,np.array([[0,1,2]],np.int32),1,20,20,factor,out)
        return out

    def test_unsigned_window_slope_not_signed_pixel_shift(self):
        for fx,fy in ((.02,-.05),(-.02,.05),(.05,.02),(0.,0.)):
            for scale in (1,2):
                x,y = 2*scale,3*scale
                geom = self.plane(fx,fy,scale,0)
                ogl = self.plane(fx,fy,scale,.5)
                self.assertAlmostEqual(1/geom[y,x],10+2*fx+3*fy,places=12)
                self.assertAlmostEqual(1/geom[y,x]-1/ogl[y,x],.5*max(abs(fx),abs(fy))/scale,places=12)
                np.testing.assert_array_equal(np.isfinite(geom),np.isfinite(ogl))

    def test_offset_applied_before_visibility_not_after(self):
        # A sloped front face is pushed behind the flat face at (2,3).
        uv = np.array([[0.,0.],[8.,0.],[0.,8.]])
        faces = np.array([[0,1,2],[3,4,5]],np.int32)
        q = np.r_[10+.05*(uv[:,0]-2)+.01,np.full(3,10.)]
        verts = np.column_stack((np.tile(uv,(2,1)),q))
        for order in (faces,np.ascontiguousarray(faces[::-1])):
            out = np.full((12,12),np.inf)
            kernel()(verts,order,2,12,12,.5,out)
            self.assertAlmostEqual(out[3,2],.1,places=12)
            self.assertTrue(np.isinf(out[10,10]))

    def test_mutually_exclusive_streams(self):
        for kwargs in ({},dict(rgbd=(),prior=())):
            with self.assertRaises(ValueError):
                Reader.estimate(None,None,None,None,**kwargs)
