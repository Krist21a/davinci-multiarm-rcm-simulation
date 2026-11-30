"""Robust plane checks are independent of the network and do not need study data."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'learn'))
from s1b_planes_v4 import planes, station_depth


class StationDepth(unittest.TestCase):
    def test_inverse_plane_with_optical_edge_outlier(self):
        y,x = np.mgrid[-3:4,-3:4]
        u = np.column_stack((x.ravel()-.15,y.ravel()+.27))
        z = 1/(10+.012*u[:,0]-.018*u[:,1])
        z[8] = .04
        self.assertAlmostEqual(station_depth(u,z),.1,places=10)

    def test_four_pts_or_collinear_inliers_do_not_define_station(self):
        self.assertIsNone(station_depth([[0,0],[1,0],[0,1],[1,1]],[.1]*4))
        self.assertIsNone(station_depth(np.column_stack((np.arange(8),np.arange(8))),np.full(8,.1)))

    def test_extrapolation_and_bimodal_depth_fail_closed(self):
        y,x = np.mgrid[:3,4:7]
        u = np.column_stack((x.ravel(),y.ravel()))
        self.assertIsNone(station_depth(u,1/(10+.12*u[:,0])))
        u = np.stack(np.meshgrid(np.arange(4),np.arange(4)),axis=-1).reshape(-1,2)
        self.assertIsNone(station_depth(u,np.where(u.sum(1)%2==0,.092,.108)))

    def test_hole_or_wrong_bank_does_not_supply_support(self):
        m = np.full((32,32),2)
        z = np.full((32,32),.1)
        z[4:20,4:20] = 0
        xy = np.array([[[11.2,11.4],[24.4,24.2]]])
        o = planes(m,z,xy,np.array([457.2,457.2,16.,16.]),np.array([True]))
        self.assertTrue(np.isnan(o).all())
