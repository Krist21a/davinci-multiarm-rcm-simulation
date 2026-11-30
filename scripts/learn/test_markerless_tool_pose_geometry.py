"""Focused CPU tests for independent markerless tool-pose geometry."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'vision'))

import markerless_tool_pose as geom


INTR = (20., 20., 100., 1.)
UV = np.array([10., 10.])


def patch_depth(z, shape=(20, 20)):
    return np.full(shape, z, dtype=np.float64)


class FixedDepthPatchTest(unittest.TestCase):
    def test_obstructed_centre_and_outer_patch_singleton(self):
        z = .12
        depth = patch_depth(z)
        depth[9:12, 9:12] = z - .004
        self.assertEqual(geom.fixed_depth_patch(depth, INTR, UV, z), 'occluded')

        # A single too-near centre pixel is still valid because the archived
        # rule uses the maximum over the centre 3x3, not a coverage count.
        depth = patch_depth(z)
        depth[10, 10] = z - .004
        self.assertEqual(geom.fixed_depth_patch(depth, INTR, UV, z), 'clear')

        depth = patch_depth(z)
        depth[6, 6] = z - .004
        self.assertEqual(geom.fixed_depth_patch(depth, INTR, UV, z), 'clear')

    def test_three_mm_threshold_uses_exact_archived_floating_rule(self):
        # This decimal pair evaluates just above -3 after binary floating-point
        # multiplication, so the archived strict `< -3` comparison is clear.
        z = .12
        d = .117
        depth = patch_depth(z)
        depth[9:12, 9:12] = d
        self.assertGreaterEqual(1000 * (d - z), -3)
        self.assertEqual(geom.fixed_depth_patch(depth, INTR, UV, z), 'clear')

        # Evaluating d as z-.003 instead of using the decimal literal gives a
        # binary value just below -3; the original strict rule occludes it.
        depth = patch_depth(z)
        depth[9:12, 9:12] = z - .003
        self.assertLess(1000 * ((z - .003) - z), -3)
        self.assertEqual(geom.fixed_depth_patch(depth, INTR, UV, z), 'occluded')

        z = .125
        depth = patch_depth(z)
        depth[9:12, 9:12] = z - .003
        self.assertLess(1000 * ((z - .003) - z), -3)
        self.assertEqual(geom.fixed_depth_patch(depth, INTR, UV, z), 'occluded')

    def test_missing_nonpositive_nonfinite_or_misshapen_patch(self):
        z = .12
        depth = patch_depth(z)
        self.assertIsNone(geom.fixed_depth_patch(depth, INTR, np.array([1., 1.]), z))
        depth[10, 10] = np.nan
        self.assertIsNone(geom.fixed_depth_patch(depth, INTR, UV, z))
        depth = patch_depth(z)
        depth[11, 11] = 0.
        self.assertIsNone(geom.fixed_depth_patch(depth, INTR, UV, z))
        self.assertIsNone(geom.fixed_depth_patch(patch_depth(z), INTR, UV, np.nan))
        with self.assertRaises(ValueError):
            geom.fixed_depth_patch(patch_depth(z, (19, 20)), INTR, UV, z)


class FitFeaturesTest(unittest.TestCase):
    def synthetic_case(self):
        points_H = np.array([
            [-.004, -.002, .000],
            [.003, -.001, .001],
            [-.002, .003, -.001],
            [.004, .002, .002],
            [-.001, -.004, .003],
            [.002, .004, -.002],
            [.000, .001, .004],
            [-.003, .000, -.003],
        ])
        side = np.array([0, 1, -1, 1, 0, -1, 1, -1])
        pivot_Y = np.array([.001, .012, -.001])
        initial_R = Rotation.from_rotvec(np.array([.03, -.02, .01])).as_matrix()
        initial_t = np.array([.012, -.004, .125])
        true_delta_t = np.array([.0012, -.0008, .0015])
        true_jaw = .34
        intr = (640., 480., 700., 1.)
        xyz = geom.jaw_points(points_H, side, pivot_Y, true_jaw) @ initial_R.T + initial_t + true_delta_t
        measured_uv = geom.project(xyz, intr)
        return points_H, side, pivot_Y, intr, initial_R, initial_t, true_delta_t, true_jaw, measured_uv

    def test_exact_synthetic_noncoplanar_fit_full_rank(self):
        points_H, side, pivot_Y, intr, initial_R, initial_t, true_delta_t, true_jaw, measured_uv = self.synthetic_case()
        fit = geom.fit_features(measured_uv, points_H, side, pivot_Y, intr, initial_R, initial_t,
                                true_jaw + .025, jaw_limits=(.05, .8), translation_radius_m=.01,
                                rotation_radius_rad=.2)
        self.assertTrue(fit.converged)
        self.assertEqual(fit.jacobian_rank, 7)
        np.testing.assert_allclose(fit.translation_m, initial_t + true_delta_t, atol=2e-6)
        self.assertAlmostEqual(fit.jaw_rad, true_jaw, delta=2e-5)
        self.assertLess(np.max(np.abs(fit.rotation - initial_R)), 2e-4)

    def test_invalid_inputs_raise_value_error(self):
        points_H, side, pivot_Y, intr, initial_R, initial_t, _, true_jaw, measured_uv = self.synthetic_case()
        kwargs = dict(jaw_limits=(.05, .8), translation_radius_m=.01, rotation_radius_rad=.2)
        with self.assertRaises(ValueError):
            geom.fit_features(measured_uv[:3], points_H[:3], side[:3], pivot_Y, intr, initial_R, initial_t, true_jaw, **kwargs)
        with self.assertRaises(ValueError):
            geom.fit_features(measured_uv, points_H, side, pivot_Y, intr, -initial_R, initial_t, true_jaw, **kwargs)
        with self.assertRaises(ValueError):
            geom.fit_features(measured_uv, points_H, side, pivot_Y, intr, initial_R, initial_t, true_jaw,
                              **{**kwargs, 'translation_radius_m': 0.})
        with self.assertRaises(ValueError):
            geom.fit_features(measured_uv, points_H, side, pivot_Y, (640., 480., -700., 1.), initial_R, initial_t,
                              true_jaw, **kwargs)


class AssessFitTest(unittest.TestCase):
    def make_fit(self, *, rank=7, converged=True):
        return geom.Fit(np.eye(3), np.array([0., 0., .12]), .3, rank, converged)

    def clear_depth(self, z=.12):
        return patch_depth(z)

    def test_refuses_deficient_rank_and_high_surface_rms(self):
        fit = self.make_fit(rank=6)
        accepted, reason = geom.assess_fit(fit, self.clear_depth(), INTR, np.zeros(3),
                                           .9, min_iou=.5, surface_rms_m=.0001)
        self.assertFalse(accepted)
        self.assertEqual(reason, 'rank_deficient')

        fit = self.make_fit()
        accepted, reason = geom.assess_fit(fit, self.clear_depth(), INTR, np.zeros(3),
                                           .9, min_iou=.5, surface_rms_m=.0005001)
        self.assertFalse(accepted)
        self.assertEqual(reason, 'surface_rms')

    def test_depth_patch_and_iou_guards(self):
        fit = self.make_fit()
        tcp_Y = np.zeros(3)
        accepted, reason = geom.assess_fit(fit, self.clear_depth(), INTR, tcp_Y, .9,
                                           min_iou=.5, surface_rms_m=.0005)
        self.assertEqual((accepted, reason), (True, 'ok'))

        occluded = self.clear_depth()
        occluded[9:12, 9:12] = .116
        accepted, reason = geom.assess_fit(fit, occluded, INTR, tcp_Y, .9,
                                           min_iou=.5, surface_rms_m=.0001)
        self.assertEqual((accepted, reason), (False, 'tcp_depth_patch'))

        accepted, reason = geom.assess_fit(fit, self.clear_depth(), INTR, tcp_Y, np.nan,
                                           min_iou=.5, surface_rms_m=.0001)
        self.assertEqual((accepted, reason), (False, 'silhouette_iou'))
        accepted, reason = geom.assess_fit(fit, self.clear_depth(), INTR, tcp_Y, .49,
                                           min_iou=.5, surface_rms_m=.0001)
        self.assertEqual((accepted, reason), (False, 'silhouette_iou'))

    def test_optical_extent_required_without_depth(self):
        fit = self.make_fit()
        accepted, reason = geom.assess_fit(fit, None, INTR, np.zeros(3), .9, min_iou=.5)
        self.assertEqual((accepted, reason), (True, 'ok'))

        for tcp_Y in (np.array([0., 0., -.2]), np.array([.2, 0., 0.])):
            with self.subTest(tcp_Y=tcp_Y):
                accepted, reason = geom.assess_fit(fit, None, INTR, tcp_Y, .9, min_iou=.5)
                self.assertEqual((accepted, reason), (False, 'tcp_outside_view'))

        accepted, reason = geom.assess_fit(fit, None, INTR, np.zeros(3), 1.01, min_iou=.5)
        self.assertEqual((accepted, reason), (False, 'silhouette_iou'))

    def test_not_converged_and_depth_requires_rms(self):
        accepted, reason = geom.assess_fit(self.make_fit(converged=False), None, INTR,
                                           np.zeros(3), .9, min_iou=.5)
        self.assertEqual((accepted, reason), (False, 'not_converged'))
        accepted, reason = geom.assess_fit(self.make_fit(), self.clear_depth(), INTR,
                                           np.zeros(3), .9, min_iou=.5)
        self.assertEqual((accepted, reason), (False, 'surface_rms'))


if __name__ == '__main__':
    unittest.main()
