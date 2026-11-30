"""Synthetic reader limits, independent optical vetoes and exact release denominators."""
import unittest
from unittest.mock import patch

import numpy as np

import eval_s1b_v4_1 as study
import s1b_reader_v4_1 as reader


class Geometry(unittest.TestCase):
    def setUp(self):
        self.rows = np.array(reader.STATIONS_V4)
        self.xyz = np.zeros((6,2,3))
        self.xyz[:,:,0] = self.rows[:,None]*reader.optical.REST_M
        self.xyz[:,:,2] = .1
        self.paired = np.ones(6,bool)

    def test_long_scale_independent_of_compressed_tail_and_missing_point(self):
        self.xyz[-1,:,0] = self.xyz[-2,:,0]+.0012
        self.xyz[2] = np.nan
        self.assertTrue(reader.stereo_segments(self.xyz,self.paired).all())
        self.xyz[:5,:,0] *= .59
        self.assertIsNone(reader.stereo_segments(self.xyz,self.paired))

    def test_missing_origin_no_long_scale_and_outside_short_pitch(self):
        self.xyz[-1,:,0] = self.xyz[-2,:,0]+.0005
        self.assertFalse(reader.stereo_segments(self.xyz,self.paired)[-1])
        self.assertIsNone(reader.stereo_segments(self.xyz,~(self.rows==0)))
        self.assertIsNone(reader.stereo_segments(self.xyz,np.isin(self.rows,[0,2,10])))

    def test_nan_bridge_needs_valid_reference_segments(self):
        centres = np.column_stack((self.rows*5,self.rows*0))
        self.xyz[4] = np.nan
        valid = self.paired[:-1].copy()
        a = np.array([40.,0.])
        fit = reader.locate(a,centres,self.paired,valid,1.,self.xyz,lambda i,j:True)
        self.assertEqual(fit[-2:],(3,5))
        self.assertAlmostEqual(fit[2],.008)
        valid[4] = False
        self.assertIsNone(reader.locate(a,centres,self.paired,valid,1.,self.xyz,lambda i,j:True))

    def test_cap_discards_not_clips_for_both_streams(self):
        centres = np.column_stack((self.rows*4,self.rows*0))
        for cur in (None,self.xyz):
            args = (centres,self.paired,self.paired[:-1],1.,cur,lambda i,j:True)
            self.assertAlmostEqual(reader.locate([42.,0.],*args)[2],.0105)
            self.assertIsNone(reader.locate([42.01,0.],*args))

    def test_same_bank_fallback_preserves_flush_veto_and_near_priority(self):
        mask = np.zeros((48,48),np.uint8)
        mask[8:40,21] = 2
        mask[8:40,25] = 3
        mask[23:25,23] = 1
        z = np.zeros(mask.shape)
        z[[14,15,16],21] = .10
        z[[14,15,16],25] = .12
        xy = np.array([[21.,23.],[25.,23.],[23.,23.]])
        k = [457.2]*2
        with patch.object(reader.optical,'peaks',return_value=(xy,np.ones(3,bool))):
            self.assertIsNone(reader.aperture(None,mask,z,k)[1])
            z[23,23] = .121
            self.assertEqual(reader.aperture(None,mask,z,k)[1],'flush_or_foreground_veto')
            z[22:25,25] = .101
            self.assertAlmostEqual(reader.bank_level(z,mask==3,xy[1],1.),.101)
            self.assertIsNone(reader.aperture(None,mask,z,k)[1])
            z[:,21] = 0
            self.assertEqual(reader.aperture(None,mask,z,k)[1],'missing_bank_depth')
            mask[mask==1] = 5
            self.assertEqual(reader.aperture(None,mask,z,k)[1],'no_aperture')

    def test_shortcuts_cannot_release(self):
        def stats(n,p):
            return dict(episodes=16,frames=271,uncut={'frames':168,'aperture_fp':0,'finite_length_fp':0},
                uncut_loaded={'frames':76},uncut_sheet={'frames':152},episode_max_error_mm={'n':n,'p50':p},
                stationary_hold={'error_mm':{'n':20,'p50':.12}},closed_eligible={'error_mm':{'n':50,'p50':.13}})
        old = {k:stats(13,1.) for k in study.base.DOMAINS}
        new = {k:stats(15,.8) for k in study.base.DOMAINS}
        self.assertTrue(study.base.passed(study.pre_checks(new,old)))
        new['main_stream_rgb_fk']['uncut']['aperture_fp'] = 1
        self.assertFalse(study.base.passed(study.pre_checks(new,old)))


if __name__=='__main__':
    unittest.main()
