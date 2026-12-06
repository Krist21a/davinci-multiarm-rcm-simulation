from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/k) for k in ('vision', 'learn')]
import m6_hinge_parallax_v5 as optical


class HingeParallaxV5(unittest.TestCase):
    def test_roi_discovers_whole_component_and_true_sensor_border(self):
        depth = np.full((32, 48), .13)
        depth[8:12, 18:21] = .03
        depth[8:12, 21:25] = .04
        depth[10:14, 44:48] = .03
        roi = np.s_[6:18, 16:20]
        (box, z, truncated), = list(optical._foreground(depth, .13, roi))
        np.testing.assert_array_equal(box, [[18, 8], [24, 11]])
        self.assertEqual(z, .04)
        self.assertFalse(truncated)
        (box, _, truncated), = list(optical._foreground(depth, .13, np.s_[9:18, 44:46]))
        np.testing.assert_array_equal(box, [[44, 10], [47, 13]])
        self.assertTrue(truncated)

    def test_minimum_size_applies_to_whole_component_not_roi_visible_pixels(self):
        depth = np.full((32, 48), .13)
        depth[2:5, 5:9] = .03
        depth[9:11, 5:7] = .03
        found = list(optical._foreground(depth, .13, np.s_[3:11, 5:7]))
        self.assertEqual(len(found), 1)
        box, z, truncated = found[0]
        np.testing.assert_array_equal(box, [[5, 2], [8, 4]])
        self.assertEqual(z, .03)
        self.assertFalse(truncated)


if __name__ == '__main__':
    unittest.main()
