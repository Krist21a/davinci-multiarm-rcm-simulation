from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/k) for k in ('vision', 'learn')]
import m6_hinge_parallax_v5_1 as optical


class HingeParallaxV5_1(unittest.TestCase):
    def edge_blob(self):
        depth = np.full((30, 40), .13)
        depth[0, 10:20] = .03
        depth[0:10, 19] = .03
        return depth

    def test_thin_sensor_edge_blob_does_not_threaten_ray_merely_through_bbox(self):
        depth = self.edge_blob()
        corners, z, truncated, pixels = next(iter(optical._foreground(depth, .13, np.s_[0:12, 8:22])))
        np.testing.assert_array_equal(corners, [[10, 0], [19, 9]])
        self.assertEqual(z, .03)
        self.assertTrue(truncated)
        self.assertIsNotNone(pixels)
        uv = np.array([[14., 4.]])
        self.assertTrue(np.all(uv[0] >= corners[0]) and np.all(uv[0] <= corners[1]))
        self.assertGreater(np.min(np.linalg.norm(pixels-uv[0], axis=1)), 2.)
        box = np.array([[30., 20.], [35., 25.]])
        self.assertFalse(optical._edge_threat(pixels, uv, box, 2.))

    def test_edge_threat_positive_when_ray_is_two_px_from_visible_foreground(self):
        depth = self.edge_blob()
        *_, pixels = next(iter(optical._foreground(depth, .13, np.s_[0:12, 8:22])))
        uv = np.array([[14., 2.]])
        box = np.array([[30., 20.], [35., 25.]])
        self.assertEqual(np.min(np.linalg.norm(pixels-uv[0], axis=1)), 2.)
        self.assertTrue(optical._edge_threat(pixels, uv, box, 2.))

    def test_edge_threat_positive_when_bank_rectangle_is_two_px_from_visible_foreground(self):
        depth = self.edge_blob()
        *_, pixels = next(iter(optical._foreground(depth, .13, np.s_[0:12, 8:22])))
        uv = np.array([[35., 20.]])
        box = np.array([[21., 0.], [25., 5.]])
        nearest = np.clip(pixels, *box)
        self.assertEqual(np.min(np.linalg.norm(pixels-nearest, axis=1)), 2.)
        self.assertTrue(optical._edge_threat(pixels, uv, box, 2.))

    def test_proposal_refuses_protected_marker_ray_outside_sensor(self):
        uv = np.array([[-1., 10.], [30., 40.], [50., 60.]])
        f = SimpleNamespace(depth=np.empty((100, 100)))
        with patch.object(optical, 'transport', return_value=(uv, None)):
            with self.assertRaisesRegex(ValueError, 'protected marker ray outside sensor'):
                optical.proposal(f, None, None, None, None, None, None, None)


if __name__ == '__main__':
    unittest.main()
