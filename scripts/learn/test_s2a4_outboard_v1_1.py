"""Data-free regression tests for the S2-A4 v1.1 outboard lift rule."""
import unittest

import numpy as np

import s2a4_outboard_reader as frozen
import s2a4_outboard_reader_v1_1 as new


K = np.array([500., 500., 191.5, 191.5])
EXPECTED = np.array([(191.5 - 183) * .1 / 500,
                     (191.5 - 190) * .1 / 500,
                     .1])


def fixture():
    mask = np.zeros((384, 384), dtype=np.int32)
    mask[160:210, 160:215] = 1
    z = np.zeros((384, 384), dtype=np.float64)
    z[mask == 1] = .1
    xy = np.full((4, 4, 2), [183., 190.], dtype=float)
    visible = np.zeros((4, 4), dtype=bool)
    visible[0, 0] = True
    return mask, z, xy, visible


def assert_only_anchor_valid(testcase, out):
    testcase.assertTrue(np.isfinite(out[0, 0]).all())
    others = np.ones((4, 4), dtype=bool)
    others[0, 0] = False
    testcase.assertTrue(np.isnan(out[others]).all())


class CentreDepthRuleTests(unittest.TestCase):
    def test_invalid_or_mismatched_centre_does_not_disturb_supported_plane(self):
        for centre in (0., np.nan, .04):
            with self.subTest(centre=centre):
                mask, z, xy, visible = fixture()
                z[190, 183] = centre
                old = frozen.lift(mask, z, xy, K, visible)
                current = new.lift(mask, z, xy, K, visible)
                self.assertTrue(np.isnan(old[0, 0]).all())
                np.testing.assert_allclose(current[0, 0], EXPECTED, atol=1e-10)
                assert_only_anchor_valid(self, current)


class SupportAndBoundaryTests(unittest.TestCase):
    def test_missing_centre_sheet_and_out_of_bounds_coordinates_reject(self):
        mask, z, xy, visible = fixture()
        mask[190, 183] = 0
        out = new.lift(mask, z, xy, K, visible)
        self.assertTrue(np.isnan(out).all())

        for x in (-.1, 383.1):
            with self.subTest(x=x):
                mask, z, xy, visible = fixture()
                mask[:] = 1
                z[:] = .1
                xy[0, 0] = [x, 190.]
                out = new.lift(mask, z, xy, K, visible)
                self.assertTrue(np.isnan(out).all())

    def test_all_zero_and_at_least_five_collinear_samples_reject(self):
        mask, z, xy, visible = fixture()
        z[:] = 0
        out = new.lift(mask, z, xy, K, visible)
        self.assertTrue(np.isnan(out).all())

        mask, z, xy, visible = fixture()
        mask[:] = 0
        mask[150:220, 182:185] = 1
        z[:] = 0
        z[mask == 1] = .1
        out = new.lift(mask, z, xy, K, visible)
        self.assertTrue(np.isnan(out).all())

    def test_wide_unsupported_depth_sawtooth_rejects(self):
        mask, z, xy, visible = fixture()
        yy, xx = np.indices(z.shape)
        z[:] = .04 + .008 * ((17*xx + 31*yy) % 97)
        out = new.lift(mask, z, xy, K, visible)
        self.assertTrue(np.isnan(out).all())

    def test_old_valid_reference_anchor_is_bit_identical(self):
        mask, z, xy, visible = fixture()
        old = frozen.lift(mask, z, xy, K, visible)
        current = new.lift(mask, z, xy, K, visible)
        np.testing.assert_allclose(current[0, 0], EXPECTED, atol=1e-10)
        assert_only_anchor_valid(self, current)
        self.assertEqual(old.tobytes(), current.tobytes())


if __name__ == '__main__':
    unittest.main()
