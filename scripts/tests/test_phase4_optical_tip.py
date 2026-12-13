"""The optical tool fit must disappear with the observed metal or material."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('analysis', 'vision')]
import phase4_optical_tip as tip
from phase4_plain_read import Datum
import phase4_work_transfer as study


class OpticalTip(unittest.TestCase):
    def setUp(self):
        self.edge = Datum(1200., 530., 0., 21., .14)
        self.rgb = np.zeros((1440, 1920, 3), dtype='u1')
        self.z = np.full(self.rgb.shape[:2], .13, 'f4')
        self.valid = np.ones_like(self.z, bool)
        self.bias = dict(open=[-.0017, .0044, .0033], closed=[-.0001, .0005, .0013])

    def metal(self, width, target=1250):
        self.rgb[:] = 0
        self.rgb[265:416, target:target+width] = [110, 110, 130]

    def predict(self):
        with patch.object(tip, 'datum', return_value=self.edge):
            return tip.estimate(self.rgb, self.z, self.valid, self.bias)

    def test_requires_optical_metal_depth_and_a_supported_shape(self):
        self.assertEqual(self.predict(), {})
        self.metal(24)
        self.assertEqual(self.predict(), {})
        self.metal(16)
        self.assertEqual(self.predict()['jaw'], 'open')
        self.metal(32)
        result = self.predict()
        self.assertEqual(result['jaw'], 'closed')
        self.assertNotIn('front_m', result)
        self.valid[:] = False
        self.assertEqual(self.predict(), {})

    def test_observed_lateral_translation_changes_the_estimate(self):
        self.metal(33)
        a = self.predict()
        self.metal(33, 1260)
        b = self.predict()
        self.assertAlmostEqual(a['tip_m'][0]-b['tip_m'][0], .13*10/2954.576195688244, places=8)
        self.assertEqual(a['tip_m'][1:], b['tip_m'][1:])

    def test_missing_reading_is_not_an_accuracy_pass(self):
        self.assertFalse(study.stats([], 4)['passed'])
        self.assertFalse(study.stats([.01]*3, 4)['passed'])
        self.assertFalse(study.stats([.01]*100+[.401], 101)['passed'])
        self.assertFalse(study.stats([.26]*4, 4)['passed'])
        self.assertTrue(study.stats([.23]*4, 4)['passed'])


if __name__ == '__main__':
    unittest.main()
