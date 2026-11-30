"""Synthetic split, optical-input, supervision and MAP checks; no dataset or weights are opened."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch

import eval_s1c_v4_1 as score
from cache_s1c_v4_1 import masks
from detector_v4_1 import local_dsnt
from markerless_tool_pose_v4_1 import Reader, map_objective, prior_rows
from train_s1c_detector_v4_1 import EPISODES, TRAIN, files_for_fit, fit_guard


class Isolation(unittest.TestCase):
    def test_holdout_denied_as_file_and_directory(self):
        self.assertEqual((len(TRAIN),len(EPISODES),len(TRAIN&set(EPISODES))),(304,16,0))
        for i in EPISODES:
            for suffix in ('.json','_main.npz','_hd.npz','/frame.npz'):
                with self.assertRaises(PermissionError):
                    fit_guard('open',(f'cache/ep{i:05d}'+suffix,))
        for i in TRAIN:
            fit_guard('open',(f'cache/ep{i:05d}_main.npz',))

    def test_fit_never_hashes_or_loads_a_held_out_archive(self):
        rows = [dict(index=i,view='main',role='fit' if i in TRAIN else 'held_out',
                     file=f'ep{i:05d}_main.npz',sha256='fake') for i in range(320)]
        def checked(path,_):
            fit_guard('open',(str(path),))
            return path
        with patch('train_s1c_detector_v4_1.data.checked',side_effect=checked) as calls:
            self.assertEqual(set(files_for_fit(rows,'main')),TRAIN)
            self.assertEqual(calls.call_count,304)

    def test_known_occluder_and_invalid_rendered_pixel_not_ignored(self):
        raw = np.full((7,7),.1)
        raw[3,3],raw[4,3],raw[0,0] = .08,0.,0.
        rz = np.full((7,7),np.inf)
        rz[2:5,3] = .1
        visible,amodal = masks(raw,rz,.3)
        self.assertEqual(visible[2:5,3].tolist(),[1,0,0])
        self.assertEqual(amodal[2:5,3].tolist(),[1,1,1])
        self.assertEqual((visible[0,0],amodal[0,0],amodal[3,2]),(255,0,255))

    def test_monocular_no_depth_and_stereo_no_fk(self):
        reader = unittest.mock.Mock()
        intr = np.array([640.,480.,457.,.3])
        image = np.zeros((480,640,3),'u1')
        base = dict(intrinsics=intr,rgb=image)
        with patch.object(score,'detect',return_value='optics') as net:
            score.solve(None,reader,dict(base,cam_R=np.eye(3),cam_t=np.zeros(3),sensor_fk_tcp_M=np.eye(4),
                                        sensor_fk_jaw_rad=.2),{},'','stream_rgb_fk',.8)
            self.assertIsNone(net.call_args.args[2])
            self.assertEqual(set(reader.estimate.call_args.kwargs),{'prior','sigma'})
            z = np.zeros((480,640),'f4')
            with patch.object(score.data,'make_stream_rgbd',return_value=(image,z,None)):
                score.solve(None,reader,dict(base,depth=z),dict(sigma_m=.001,rgbd_seed=2),'','stream_rgbd',None)
            self.assertEqual(set(reader.estimate.call_args.kwargs),{'rgbd'})
        with self.assertRaises(ValueError):
            Reader.estimate(None,None,None,None,rgbd=True,prior=True)

    def test_map_prior_derivative_and_axis_scale(self):
        x = np.array([.012,-.018,.03,.0008,-.001,.0003,.24])
        j0 = .22
        rng = np.random.default_rng(73)
        M = rng.normal(size=(12,7))
        fn = map_objective(lambda a:(M@a,M),.72,j0)
        r,J = fn(x)
        numeric = np.stack([(fn(x+d)[0]-fn(x-d)[0])/(2e-7) for d in 1e-7*np.eye(7)],1)
        np.testing.assert_allclose(J,numeric,atol=2e-7,rtol=2e-7)
        pri,_ = prior_rows(x,j0)
        np.testing.assert_allclose(pri[3:6]*.001443,x[3:6])
        self.assertAlmostEqual(pri[-1]*np.deg2rad(1.155),.02)
        self.assertEqual(r.shape,(12+7,))

    def test_local_dsnt_resolves_fractional_position_and_backpropagates(self):
        u = torch.arange(9).float()
        logits = (-((u[None,:]-4.25)**2+(u[:,None]-3.75)**2)/.8)[None,None].requires_grad_()
        xy = local_dsnt(logits,torch.tensor([[[4,4]]]))
        torch.testing.assert_close(xy,torch.tensor([[[4.25,3.75]]]),atol=.004,rtol=0.)
        xy.sum().backward()
        self.assertGreater(float(logits.grad.abs().sum()),.1)

    def test_one_miss_or_absent_statistic_blocks_all_domains(self):
        g = dict(frames=271,clear=253,blocked=18,blocked_rejected=18,blocked_false_accept=0,clear_coverage=.90,
                 axes_signed_mm={'Z':{'p50':-.12}},clear_tcp=dict(n=227,p50_m=.0008,outlier_gt_2mm_rate=.02))
        whole = {k:copy.deepcopy(g) for k in score.DOMAINS}
        sig = {k:{'sigma_coord_px':.1} for k in score.DOMAINS}
        rules = dict(accepted_outlier_rate_max_exclusive=.05,rgbd_clear_coverage_min=.80,
                     rgbd_abs_signed_z_median_max_exclusive_mm=.20,fk_clear_coverage_min=.85,
                     fk_p50_max_exclusive_m=.0012,fk_sigma_max_px={'main':.20,'hd':.42})
        self.assertTrue(score.passed(score.checks(whole,sig,rules)))
        whole['hd_stream_rgbd']['blocked_false_accept'] = 1
        self.assertFalse(score.passed(score.checks(whole,sig,rules)))
        whole['hd_stream_rgbd']['blocked_false_accept'] = 0
        sig['main_stream_rgb_fk']['sigma_coord_px'] = None
        self.assertFalse(score.passed(score.checks(whole,sig,rules)))

    def test_dcal_data_unreachable_when_authorization_fails(self):
        with patch.object(score,'authorize',side_effect=PermissionError), patch.object(score,'bind') as bind, \
             patch.object(score.data,'split_manifest') as manifest:
            with self.assertRaises(PermissionError):
                score.dcal()
            bind.assert_not_called()
            manifest.assert_not_called()
