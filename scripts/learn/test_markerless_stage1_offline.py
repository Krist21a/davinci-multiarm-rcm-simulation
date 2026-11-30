import unittest

import numpy as np
import torch

import markerless_stage1_data as data
from calibrate_conformal_stage1 import conformal, interval_m, measure


class Stage1OfflineTests(unittest.TestCase):
    def test_holdout_is_rejected_at_manifest_boundary(self):
        with self.assertRaisesRegex(ValueError,'H1 is hard-locked'):
            data.split_manifest('H1_holdout')

    def test_exact_order_and_abstentions(self):
        s = conformal([i*.001 for i in range(40)])
        self.assertEqual((s['n'],s['k'],s['status']),(40,39,'calibrated'))
        self.assertAlmostEqual(s['radius_m'],.038)
        s = conformal([.001]*38+[None,None])
        self.assertEqual((s['n'],s['k'],s['status'],s['radius_m']),(38,38,'ABSTAIN',None))
        self.assertIsNone(conformal([None]*40)['radius_m'])
        with self.assertRaises(ValueError):
            conformal([np.nan])
        self.assertIsNone(interval_m(.0095,s['radius_m']))
        lo,hi = interval_m(.0095,.001)
        self.assertAlmostEqual(lo,.0085)
        self.assertAlmostEqual(hi,.0105)

    def test_rgb_fk_without_tool_prior_only_reads_rgb_and_intrinsics(self):
        rgb = np.zeros((480,640,3),np.uint8)
        intr = np.array([640,480,470.,.3])
        out,depth,k,prior = data.sensor_crop(dict(rgb=rgb,intrinsics=intr),{},
                                             'main','stream_rgb_fk')
        self.assertEqual(out.shape,(384,384,3))
        self.assertIsNone(depth)
        self.assertIsNone(prior)
        np.testing.assert_array_equal(k,[470.,470.,191.5,191.5])

    def test_no_aperture_does_not_yield_a_cut_length_even_when_banks_track(self):
        mask = np.zeros((384,384),np.uint8)
        mask[160:195,170:180] = 2
        mask[160:195,198:208] = 3
        pred = dict(mask=torch.nn.functional.one_hot(torch.from_numpy(mask).long(),5).permute(2,0,1)[None],
                    forward=torch.zeros(1,2,96,96),backward=torch.zeros(1,2,96,96))
        result = measure(mask,pred,None,None,np.array([460.,460.,191.5,191.5]))
        self.assertIsNone(result['s_m'])
        self.assertEqual(result['reason'],'no_visible_aperture')
        pred['backward'][:,0] = 1.6
        result = measure(mask,pred,None,None,np.array([460.,460.,191.5,191.5]))
        self.assertIsNone(result['s_m'])
        self.assertEqual(result['reason'],'no_cycle_consistent_bilateral_chart')


if __name__=='__main__':
    unittest.main()
