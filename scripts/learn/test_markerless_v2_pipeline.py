"""Synthetic invariants for the v2 optics, loss and registration boundaries."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

import calibrate_conformal_stage1_v2 as cal
import s1c_features_v1 as tool
from slit_lip_track_net_v2 import STATIONS, gaussian_loss, losses
from s1b_station_context_v2 import StationTracker


class Optics(unittest.TestCase):
    def test_no_depth_may_be_borrowed_from_banks(self):
        mask = np.zeros((40,40),np.uint8)
        mask[15:26,12:19],mask[15:26,21:28],mask[15:26,19:21] = 2,3,1
        z = np.where(mask!=0,.1,0.)
        gap = np.column_stack(np.where(mask==1))[:,::-1]
        lips = np.array([[18,20],[21,20]])
        z[mask==1] = z[20,18] = z[20,21] = 0.
        result = lambda: cal.gap_depth(mask,z,lips,gap,np.array([19,20]))
        self.assertEqual(result(),'gap_interior_all_invalid')
        z[mask==1] = .101
        self.assertEqual(result(),'no_measured_depth_gap')
        z[mask==1] = .105
        self.assertIsNone(result())

    def test_visible_entry_not_screen_y_and_no_full_span_extrapolation(self):
        h = 80
        mask = np.zeros((h,h),np.uint8)
        rows = (0,4,8,13)
        uv = np.array([[[24,55-2*j],[32,55-2*j]] for j in rows])
        mask[24:57,23:26],mask[24:57,31:34] = 2,3
        mask[58:60,27:29] = 4
        points = np.vstack((np.zeros((3,2),int),uv.reshape(-1,2)))
        vis = np.ones(len(points),bool)
        vis[-2:] = False
        k = np.array([200.,200.,40.,40.])
        with patch.object(cal,'peaks',return_value=(points,vis)):
            chart,reason = cal.seed_chart(None,mask,None,k)
            self.assertIsNone(reason)
            self.assertEqual(chart[1].tolist(),[True,True,True,False])
            self.assertLess(chart[0][2,0,1],chart[0][0,0,1])
            mask[mask==4] = 0
            self.assertEqual(cal.seed_chart(None,mask,None,k)[1],'entry_tool_unobserved')
            mask[58:60,27:29] = 4
            self.assertEqual(cal.seed_chart(None,mask,np.full(mask.shape,.02),k)[1],
                             'uncorroborated_reference_metric_scale')

    def test_no_visibility_collapse_or_single_pixel_heat(self):
        model = StationTracker()
        x = torch.zeros(1,4,32,32)
        pred = model(x,x,torch.ones(1,4))
        self.assertEqual(tuple(pred['heat'].shape),(1,3+len(STATIONS)*2,32,32))
        target = dict(mask=torch.full((1,32,32),255),from_xy=torch.zeros(1,28,2),to_xy=torch.zeros(1,28,2),
                      track_ok=torch.zeros(1,28,dtype=torch.bool),anchor_ok=torch.zeros(1,28,dtype=torch.bool),
                      points=torch.zeros(1,3,2),point_ok=torch.zeros(1,3,dtype=torch.bool))
        pred['visibility'] = torch.full_like(pred['visibility'],4.,requires_grad=True)
        l = losses(pred,target)
        self.assertEqual(l['heat'].item(),0.)
        l['visibility'].backward()
        self.assertTrue((pred['visibility'].grad>0).all())
        logits = torch.zeros((1,1,32,32),requires_grad=True)
        gaussian_loss(logits,torch.tensor([[[16.,16.]]]),torch.tensor([[True]])).backward()
        self.assertLess(logits.grad[0,0,16,18].item(),0.)
        self.assertGreater(logits.grad[0,0,0,0].item(),0.)

    def test_detector_calls_pose_gate_or_abstains(self):
        model = tool.ToolDetector().eval()
        with torch.no_grad():
            seg,heat,vis = model(torch.zeros(1,4,32,32))
        self.assertEqual(heat.shape[1],len(tool.NAMES))
        out = seg,heat,vis.fill_(-10)
        k = np.array([460,460,191.5,191.5])
        with self.assertRaises(ValueError):
            tool.pose_from_detection(out,{},k,.3,depth=np.zeros((32,32)),prior=(None,0))
        self.assertFalse(tool.pose_from_detection(out,{},k,.3,depth=np.zeros((32,32)))['valid'])

    def test_conformal_minimum_unchanged(self):
        self.assertIsNone(cal.v1.conformal([.001]*38)['radius_m'])
        self.assertEqual(cal.v1.conformal([.001]*39)['k'],38)
        self.assertEqual(cal.v1.conformal([.001]*40)['k'],39)


if __name__=='__main__':
    unittest.main()
