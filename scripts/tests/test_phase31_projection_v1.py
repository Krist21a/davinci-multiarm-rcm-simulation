"""Synthetic geometry tests for the pure Phase 3.1 projection helpers."""
from pathlib import Path
import sys
import unittest

import numpy as np
from shapely.geometry import Polygon

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS / 'vision'))

from phase31_projection_v1 import lift, mask_polygons, pose_at, project, rotation


class RotationAndPoseTests(unittest.TestCase):
    def test_positive_yaw_is_minimal_rotation_toward_positive_x(self):
        home = np.array([0.0, 0.0, 1.0])
        x = np.array([1.0, 0.0, 0.0])
        y = np.array([0.0, 1.0, 0.0])
        result = rotation(home, x, y, [45.0, 0.0])
        half = np.sqrt(0.5)
        expected = np.array([[half, 0.0, half], [0.0, 1.0, 0.0], [-half, 0.0, half]])
        np.testing.assert_allclose(result, expected, atol=1e-12)
        np.testing.assert_allclose(result @ home, [half, 0.0, half], atol=1e-12)
        np.testing.assert_allclose(result @ y, y, atol=1e-12)
        scaled = rotation(np.array([0.0, 0.0, 2.0]), x, y, [45.0, 0.0])
        scaled_direction = np.array([1.0, 0.0, 2.0]) / np.sqrt(5.0)
        np.testing.assert_allclose(scaled @ home, scaled_direction, atol=1e-12)

    def test_rotation_rejects_degenerate_and_opposite_targets(self):
        home = np.array([0.0, 0.0, 1.0])
        x = np.array([1.0, 0.0, 0.0])
        y = np.array([0.0, 1.0, 0.0])
        with self.assertRaises(ValueError):
            rotation(home, np.array([0.0, 0.0, -1.0]), y, [45.0, 0.0])
        with self.assertRaises(ValueError):
            rotation(home, np.array([0.0, 0.0, -2.0]), y, [45.0, 0.0])
        with self.assertRaises(ValueError):
            rotation(home, x, y, [np.inf, 0.0])

    def test_unchanged_pose_is_identity(self):
        R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        t = np.array([1.0, 2.0, 3.0])
        pivot = np.array([4.0, 5.0, 6.0])
        args = ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [10.0, -5.0], [10.0, -5.0])
        R1, t1 = pose_at(R, t, pivot, *args)
        np.testing.assert_allclose(R1, R, atol=1e-12)
        np.testing.assert_allclose(t1, t, atol=1e-12)

    def test_pose_rotation_is_analytic_about_rcm_pivot(self):
        R0 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        pivot = np.array([1.0, 2.0, 3.0])
        offset = np.array([0.0, 0.0, 0.1])
        t0 = pivot + offset
        args = ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        D = rotation(*args, [45.0, 0.0])
        R1, t1 = pose_at(R0, t0, pivot, *args, [0.0, 0.0], [45.0, 0.0])
        np.testing.assert_allclose(R1, D @ R0, atol=1e-12)
        np.testing.assert_allclose(t1, pivot + D @ offset, atol=1e-12)
        self.assertGreater(t1[0] - pivot[0], 0.0)
        fixed_R, fixed_t = pose_at(R0, pivot, pivot, *args, [0.0, 0.0], [45.0, 0.0])
        np.testing.assert_allclose(fixed_t, pivot, atol=1e-12)


class LiftProjectTests(unittest.TestCase):
    def test_principal_point_signs_and_project_round_trip(self):
        wh = np.array([1280.0, 960.0])
        focal = 1000.0
        R = np.eye(3)
        t = np.array([1.0, 2.0, 3.0])
        uv = np.array([[639.5, 479.5], [649.5, 479.5], [639.5, 489.5]])
        world = lift(uv, 2.0, R, t, wh, focal)
        expected_local = np.array([[0.0, 0.0, 2.0], [-0.02, 0.0, 2.0], [0.0, -0.02, 2.0]])
        np.testing.assert_allclose(world - t, expected_local, atol=1e-12)
        np.testing.assert_allclose(project(world, R, t, wh, focal), uv, atol=1e-10)

    def test_per_point_depth_round_trip(self):
        wh = np.array([100.0, 80.0])
        focal = 50.0
        R = np.eye(3)
        t = np.zeros(3)
        uv = np.array([[49.5, 39.5], [40.0, 30.0], [60.0, 55.0]])
        z = np.array([1.0, 2.0, 3.0])
        world = lift(uv, z, R, t, wh, focal)
        np.testing.assert_allclose(world[:, 2], z, atol=1e-12)
        np.testing.assert_allclose(project(world, R, t, wh, focal), uv, atol=1e-10)

    def test_invalid_depth_focal_and_behind_camera_are_rejected(self):
        wh = np.array([100.0, 80.0])
        uv = np.array([[49.5, 39.5], [40.0, 30.0]])
        for z in (0.0, -1.0, np.nan, [1.0, 0.0], [1.0, 2.0, 3.0]):
            with self.subTest(z=z), self.assertRaises(ValueError):
                lift(uv, z, np.eye(3), np.zeros(3), wh, 50.0)
        with self.assertRaises(ValueError):
            lift(uv, 1.0, np.eye(3), np.zeros(3), wh, 0.0)
        with self.assertRaises(ValueError):
            project(np.array([[0.0, 0.0, -1.0]]), np.eye(3), np.zeros(3), wh, 50.0)


class MaskPolygonTests(unittest.TestCase):
    def test_single_pixel_footprint_uses_input_uv_coordinate_frame(self):
        mask = np.zeros((4, 5), dtype=bool)
        mask[1, 2] = True
        result = mask_polygons(mask)
        self.assertEqual(len(result), 1)
        outer, holes = result[0]
        self.assertEqual(holes, [])
        self.assertAlmostEqual(Polygon(outer).area, 1.0)
        np.testing.assert_allclose(outer.min(axis=0), [1.5, 0.5])
        np.testing.assert_allclose(outer.max(axis=0), [2.5, 1.5])

    def test_mask_hole_is_preserved_and_area_counts_true_pixels(self):
        mask = np.zeros((5, 5), dtype=bool)
        mask[1:4, 1:4] = True
        mask[2, 2] = False
        result = mask_polygons(mask)
        self.assertEqual(len(result), 1)
        outer, holes = result[0]
        self.assertEqual(len(holes), 1)
        self.assertAlmostEqual(Polygon(outer, holes).area, float(mask.sum()))
        np.testing.assert_allclose(holes[0].min(axis=0), [1.5, 1.5])
        np.testing.assert_allclose(holes[0].max(axis=0), [2.5, 2.5])

    def test_disconnected_runs_remain_separate_and_area_counts_true_pixels(self):
        mask = np.zeros((3, 5), dtype=bool)
        mask[0, 0] = True
        mask[0, 3] = True
        result = mask_polygons(mask)
        self.assertEqual(len(result), 2)
        total_area = sum(Polygon(outer, holes).area for outer, holes in result)
        self.assertAlmostEqual(total_area, float(mask.sum()))
        for outer, holes in result:
            self.assertEqual(holes, [])
            self.assertAlmostEqual(Polygon(outer).area, 1.0)

    def test_invalid_masks_are_rejected(self):
        with self.assertRaises(ValueError):
            mask_polygons(np.zeros((2, 2), dtype=bool))
        with self.assertRaises(ValueError):
            mask_polygons(np.zeros((2, 2, 1), dtype=bool))
        with self.assertRaises(ValueError):
            mask_polygons(np.array([[0, 2], [0, 1]]))


if __name__ == '__main__':
    unittest.main()
