"""Data-free synthetic tests for the S2-A2 outer-width observer."""
import copy
import unittest

import numpy as np

from s2a2_outer import colour_counts, compare, observe, sanitize, xyz


INTR = np.array([640., 480., 500., 1.])
NEUTRAL = np.array([50, 60, 68], dtype=np.uint8)
SHEET = np.array([172, 77, 96], dtype=np.uint8)


def base_packet():
    rgb = np.full((480, 640, 3), NEUTRAL, np.uint8)
    z = np.full((480, 640), .15, np.float32)
    return rgb, z


def sheet_packet(x0=260, x1=380):
    rgb, z = base_packet()
    rgb[210:270, x0:x1] = SHEET
    z[210:270, x0:x1] = .1
    return rgb, z


def valid_reference():
    rgb, z = sheet_packet()
    return observe(rgb, z, INTR)


class OuterGeometryTests(unittest.TestCase):
    def test_intact_24x12mm_reference_and_self_compare_in_band(self):
        ref = valid_reference()
        self.assertIsNone(ref['reason'])
        self.assertEqual(len(ref['widths_mm']), 5)
        self.assertTrue(all(np.isfinite(ref['widths_mm'])))
        np.testing.assert_allclose(ref['widths_mm'], 24., atol=.25)
        out = compare(ref, ref)
        self.assertEqual(out['action'], 'in_band')
        self.assertLess(abs(out['e_out_mm']), 1e-7)
        self.assertLess(abs(out['mad_out_mm']), 1e-7)

    def test_two_mm_narrower_current_returns_would_pull_positive_convention(self):
        ref = valid_reference()
        rgb, z = sheet_packet(265, 375)
        cur = observe(rgb, z, INTR, reference=ref)
        self.assertIsNone(cur['reason'])
        out = compare(ref, cur)
        self.assertEqual(out['action'], 'would_pull')
        self.assertLess(abs(out['e_out_mm'] - 2.), .25)

    def test_xyz_signed_projection_centre_and_plus_minus_ten_pixels(self):
        centre = xyz(319.5, 239.5, .1, INTR)
        np.testing.assert_allclose(centre, [0., 0., .1], atol=1e-12)
        np.testing.assert_allclose(xyz(329.5, 239.5, .1, INTR), [-.002, 0., .1], atol=1e-12)
        np.testing.assert_allclose(xyz(309.5, 239.5, .1, INTR), [.002, 0., .1], atol=1e-12)
        np.testing.assert_allclose(xyz(319.5, 229.5, .1, INTR), [0., .002, .1], atol=1e-12)
        np.testing.assert_allclose(xyz(319.5, 249.5, .1, INTR), [0., -.002, .1], atol=1e-12)


class OuterRejectionTests(unittest.TestCase):
    def assert_unusable(self, rgb, z):
        out = observe(rgb, z, INTR)
        self.assertIsNotNone(out['reason'])
        self.assertEqual(len(out['widths_mm']), 5)
        self.assertTrue(all(x is None for x in out['widths_mm']))

    def test_no_sheet_uniform_fullfield_pink_blank_and_closer_neutral_do_not_trigger(self):
        rgb, z = base_packet()
        self.assert_unusable(rgb, z)

        pink = np.full((480, 640, 3), SHEET, np.uint8)
        pink_z = np.full((480, 640), .1, np.float32)
        self.assert_unusable(pink, pink_z)

        blank = np.zeros((480, 640, 3), np.uint8)
        blank_z = np.zeros((480, 640), np.float32)
        self.assert_unusable(blank, blank_z)

        close_rgb, close_z = base_packet()
        close_rgb[180:300, 220:420] = NEUTRAL
        close_z[180:300, 220:420] = .08
        self.assert_unusable(close_rgb, close_z)

    def test_nearer_neutral_right_wing_and_exterior_denies_strips_without_positive_request(self):
        ref = valid_reference()
        rgb, z = sheet_packet()
        rgb[200:280, 350:410] = NEUTRAL
        z[200:280, 350:410] = .08
        cur = observe(rgb, z, INTR, reference=ref)
        self.assertGreaterEqual(sum(x is None for x in cur['widths_mm']), 3)
        out = compare(ref, cur)
        self.assertEqual(out['action'], 'missing')
        self.assertIsNone(out['e_out_mm'])
        self.assertFalse(out['usable'])


class SanitizeTests(unittest.TestCase):
    def test_archive_palette_erased_without_mutating_originals_or_leaving_sheet(self):
        rgb, z = base_packet()
        colours = ([0, 255, 255], [255, 255, 0], [255, 0, 255], [0, 255, 0], [32, 235, 35])
        positions = []
        for i, colour in enumerate(colours):
            y = 100 + 12 * i
            x = 100 + 12 * i
            rgb[y:y + 3, x:x + 3] = colour
            positions.append((y + 1, x + 1))
        original_rgb = rgb.copy()
        original_z = z.copy()
        before = colour_counts(rgb)
        self.assertGreater(before['ink_px'], 0)
        self.assertGreater(before['marker_colour_px'], 0)
        clean_rgb, clean_z, audit = sanitize(rgb, z)
        self.assertEqual(colour_counts(clean_rgb), dict(ink_px=0, marker_colour_px=0))
        for y, x in positions:
            self.assertEqual(clean_z[y, x], 0.)
        np.testing.assert_array_equal(rgb, original_rgb)
        np.testing.assert_array_equal(z, original_z)
        self.assertEqual(audit['after'], dict(ink_px=0, marker_colour_px=0))
        self.assertGreater(audit['erased_px'], 0)
        self.assertIsNotNone(observe(clean_rgb, clean_z, INTR)['reason'])


class CompareAbstentionTests(unittest.TestCase):
    def test_missing_and_dispersion_are_separate_abstentions(self):
        ref = valid_reference()
        cur = copy.deepcopy(valid_reference())

        missing = copy.deepcopy(cur)
        missing['widths_mm'][:3] = [None, None, None]
        out = compare(ref, missing)
        self.assertEqual(out['action'], 'missing')
        self.assertIsNone(out['e_out_mm'])
        self.assertIsNone(out['mad_out_mm'])
        self.assertFalse(out['usable'])

        dispersed = copy.deepcopy(cur)
        deltas = [-1., -.5, 0., .5, 1.]
        dispersed['widths_mm'] = [w + d for w, d in zip(ref['widths_mm'], deltas)]
        out = compare(ref, dispersed)
        self.assertEqual(out['action'], 'dispersion')
        self.assertFalse(out['usable'])


if __name__ == '__main__':
    unittest.main()
