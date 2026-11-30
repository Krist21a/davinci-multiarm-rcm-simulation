"""No raw dataset or checkpoint is needed to test optical routing and release conditions."""
import copy
import unittest
from unittest.mock import patch

import torch

import cache_s1b_v4 as cache
import eval_s1b_v4 as score
from train_slit_lip_tracker_v4 import paired_inputs
from slit_lip_track_net_v4 import TrackerV4


class SeparateInputs(unittest.TestCase):
    def test_holdout_denied_before_any_read(self):
        with patch.object(cache.sys,'addaudithook') as install:
            cache.guard('D_train',True)
        check = install.call_args.args[0]
        for i in cache.HOLD:
            for name in (f'D_train/ep{i:05d}/sensor.npz',f'_cache_s1b_v4/ep{i:05d}_main.npz'):
                with self.assertRaises(PermissionError):
                    check('open',(name,'rb',0))
        for s in ('D_cal','D_val','H1_holdout'):
            with self.assertRaises(PermissionError):
                check('os.scandir',(s+'/x',))

    def test_same_optics_monocular_channel_zero_and_displacement_unknown_outside_tile(self):
        torch.set_num_threads(2)
        x = paired_inputs(torch.zeros((1,384,384,3),dtype=torch.uint8),torch.ones(1,384,384))
        self.assertEqual(float(x[1,3].abs().max()),0)
        self.assertEqual(float(x[0,3].min()),4.)
        self.assertTrue(torch.equal(x[:1,:3],x[1:,:3]))
        net = TrackerV4('main').eval()
        with torch.no_grad():
            pred = net.predict_full(x[:1],x[:1],torch.ones(1,4))
        self.assertEqual(pred['heat'].shape,(1,15,384,384))
        self.assertEqual(pred['mask'].shape,(1,6,384,384))
        self.assertEqual(int(torch.isfinite(pred['forward'][0,0]).sum()),96**2)

    def test_one_uncut_support_even_without_a_length_blocks_all_domains(self):
        s = dict(episodes=16,frames=271,uncut_sheet=dict(frames=152),uncut=dict(frames=168,aperture_fp=0,finite_length_fp=0),
                 episode_max_error_mm=dict(n=14,p50=.8),stationary_hold=dict(error_mm=dict(n=12,p50=.05)))
        old = {k:dict(s,episode_max_error_mm=dict(n=10,p50=1.0)) for k in score.DOMAINS}
        new = {k:copy.deepcopy(s) for k in score.DOMAINS}
        self.assertTrue(score.passed(score.qualify(new,old)))
        new['hd_stream_rgb_fk']['uncut']['aperture_fp'] = 1
        self.assertFalse(score.passed(score.qualify(new,old)))

    def test_small_effective_sample_does_not_authorize_calibration_release(self):
        def d(n,r):
            return dict(n=n,k=n,radius_m=r,status='calibrated')
        prev = {k:d(22,.003) for k in score.DOMAINS}
        new = {k:d(32,.002) for k in score.DOMAINS}
        s = {k:dict(uncut=dict(aperture_fp=0,finite_length_fp=0),stationary_hold=dict(error_mm=dict(n=10,p50=.07)))
             for k in score.DOMAINS}
        self.assertTrue(score.passed(score.calibration_checks(new,s,prev)))
        new['main_stream_rgbd'] = d(29,.002)
        self.assertFalse(score.passed(score.calibration_checks(new,s,prev)))
