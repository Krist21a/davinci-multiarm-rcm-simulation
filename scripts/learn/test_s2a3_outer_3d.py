"""Data-free synthetic tests for the S2-A3 three-dimensional outer observer."""
import unittest

import numpy as np

from s2a3_outer_3d import compare, observe


W, H, F = 640, 480, 500.
INTR = np.array([W, H, F, .4])
NEUTRAL = np.array([48, 56, 67], dtype=np.uint8)
SHEET = np.array([170, 98, 91], dtype=np.uint8)
DARK = np.array([8, 10, 12], dtype=np.uint8)
THETA = np.deg2rad(55.)


def sheet_scene(width=.024, theta=THETA, split=False, background_z=.20):
    yy, xx = np.indices((H, W))
    rays = np.stack(((W / 2 - .5 - xx) / F,
                     (H / 2 - .5 - yy) / F,
                     np.ones_like(xx, dtype=float)), axis=-1)
    transverse = np.array([1., 0., 0.])
    axial = np.array([0., np.cos(theta), np.sin(theta)])
    normal = np.cross(transverse, axial)
    centre = np.array([.036, 0., .10])
    with np.errstate(divide='ignore', invalid='ignore'):
        depth = (centre @ normal) / (rays @ normal)
    points = rays * depth[..., None] - centre
    along_t = points @ transverse
    along_a = points @ axial
    inside = ((np.abs(along_t) <= width / 2) &
              (np.abs(along_a) <= .0065) &
              np.isfinite(depth) & (depth > 0))

    rgb = np.full((H, W, 3), NEUTRAL, np.uint8)
    z = np.full((H, W), background_z, np.float32)
    z[inside] = depth[inside].astype(np.float32)
    rgb[inside] = SHEET

    if split:
        open_band = inside & (np.abs(along_t) < .004)
        rgb[open_band] = DARK
        z[open_band] = background_z

    geometry = dict(points=points, along_t=along_t, along_a=along_a,
                    transverse=transverse, axial=axial, normal=normal)
    return rgb, z, geometry


def valid_reference():
    rgb, z, _ = sheet_scene()
    return observe(rgb, z, INTR)


def finite_widths(record):
    return [x for x in record['widths_mm'] if x is not None and np.isfinite(x)]


class Outer3DGeometryTests(unittest.TestCase):
    def test_oblique_full_sensor_dimensions_and_right_handed_axes(self):
        rgb, z, geometry = sheet_scene()
        out = observe(rgb, z, INTR)
        self.assertIsNone(out['reason'])
        widths = finite_widths(out)
        self.assertGreaterEqual(len(widths), 3)
        self.assertAlmostEqual(float(np.median(widths)), 24., delta=.5)
        self.assertAlmostEqual(out['extent_mm'][0], 24., delta=.5)
        self.assertAlmostEqual(out['extent_mm'][1], 13., delta=.5)

        e_trans = np.asarray(out['e_trans'], dtype=float)
        e_axial = np.asarray(out['e_axial'], dtype=float)
        e_norm = np.asarray(out['e_norm'], dtype=float)
        self.assertAlmostEqual(np.linalg.norm(e_trans), 1., delta=1e-6)
        self.assertAlmostEqual(np.linalg.norm(e_axial), 1., delta=1e-6)
        self.assertAlmostEqual(np.linalg.norm(e_norm), 1., delta=1e-6)
        self.assertAlmostEqual(e_trans @ e_axial, 0., delta=1e-6)
        self.assertAlmostEqual(e_trans @ e_norm, 0., delta=1e-6)
        self.assertAlmostEqual(e_axial @ e_norm, 0., delta=1e-6)
        self.assertGreater(abs(e_axial @ geometry['axial']), .90)
        basis = np.stack((e_trans, e_axial, e_norm))
        self.assertAlmostEqual(np.linalg.det(basis), 1., delta=1e-6)

    def test_self_compare_is_in_band_with_zero_error(self):
        ref = valid_reference()
        out = compare(ref, ref)
        self.assertEqual(out['action'], 'in_band')
        self.assertTrue(out['usable'])
        self.assertLess(abs(out['e_out_mm']), 1e-7)
        self.assertLess(abs(out['mad_out_mm']), 1e-7)

    def test_three_mm_narrower_current_returns_positive_would_pull(self):
        ref = valid_reference()
        rgb, z, _ = sheet_scene(width=.021)
        cur = observe(rgb, z, INTR, reference=ref)
        self.assertIsNone(cur['reason'])
        out = compare(ref, cur)
        self.assertEqual(out['action'], 'would_pull')
        self.assertTrue(out['usable'])
        self.assertLess(abs(out['e_out_mm'] - 3.), .7)

    def test_central_open_band_over_thirty_percent_keeps_independent_wings_valid(self):
        ref = valid_reference()
        rgb, z, _ = sheet_scene(split=True)
        cur = observe(rgb, z, INTR, reference=ref)
        self.assertIsNone(cur['reason'])
        self.assertGreaterEqual(len(finite_widths(cur)), 3)
        out = compare(ref, cur)
        self.assertEqual(out['action'], 'in_band')
        self.assertTrue(out['usable'])
        self.assertLess(abs(out['e_out_mm']), .7)


class Outer3DRejectionTests(unittest.TestCase):
    def assert_no_positive_request(self, rgb, z):
        ref = valid_reference()
        cur = observe(rgb, z, INTR, reference=ref)
        self.assertIsNotNone(cur['reason'])
        out = compare(ref, cur)
        self.assertEqual(out['action'], 'missing')
        self.assertFalse(out['usable'])
        self.assertIsNone(out['e_out_mm'])

    def test_closer_neutral_right_boundary_and_exterior_is_missing_not_pull(self):
        ref = valid_reference()
        rgb, z, geometry = sheet_scene()
        nearer = ((geometry['along_t'] > .007) &
                  (geometry['along_t'] < .018) &
                  (np.abs(geometry['along_a']) < .009))
        rgb[nearer] = NEUTRAL
        z[nearer] = .055
        cur = observe(rgb, z, INTR, reference=ref)
        self.assertIsNotNone(cur['reason'])
        out = compare(ref, cur)
        self.assertEqual(out['action'], 'missing')
        self.assertFalse(out['usable'])
        self.assertIsNone(out['e_out_mm'])

    def test_invalid_blank_opaque_fullfield_pink_and_distant_neutral_make_no_request(self):
        blank_rgb = np.zeros((H, W, 3), np.uint8)
        blank_z = np.zeros((H, W), np.float32)
        self.assert_no_positive_request(blank_rgb, blank_z)

        opaque_rgb = np.full((H, W, 3), NEUTRAL, np.uint8)
        opaque_z = np.full((H, W), .10, np.float32)
        self.assert_no_positive_request(opaque_rgb, opaque_z)

        pink_rgb = np.full((H, W, 3), SHEET, np.uint8)
        pink_z = np.full((H, W), .10, np.float32)
        self.assert_no_positive_request(pink_rgb, pink_z)

        distant_rgb = np.full((H, W, 3), NEUTRAL, np.uint8)
        distant_z = np.full((H, W), .38, np.float32)
        self.assert_no_positive_request(distant_rgb, distant_z)

    def test_zero_depth_holes_in_exterior_do_not_count_as_sheet_jump(self):
        rgb, z, _ = sheet_scene(background_z=0.)
        out = observe(rgb, z, INTR)
        self.assertEqual(out['reason'], 'insufficient_bilateral_3d_edges')
        self.assertEqual(finite_widths(out), [])
        self.assertFalse(compare(valid_reference(), out)['usable'])

    def test_physically_tiny_sheet_is_not_accepted(self):
        rgb, z, _ = sheet_scene(width=.004)
        self.assert_no_positive_request(rgb, z)


if __name__ == '__main__':
    unittest.main()
