"""Data-free synthetic tests for the S2-A4 outboard optical reader."""
import unittest

import numpy as np
import torch

from s2a4_outboard_net import OutboardTrackerV1
from s2a4_outboard_reader import decide, lift, track


ROWS = (4, 6, 8, 10)
COLS = (1, 9, 14, 22)
XCOLS = np.array([-.011, -.003, .002, .010])
K = np.array([500., 500., 191.5, 191.5])


def base_grid(xcols=XCOLS):
    out = np.full((4, 4, 3), np.nan)
    for r, row in enumerate(ROWS):
        for c, x in enumerate(xcols):
            out[r, c] = [x, .001 * row, .1]
    return out


def masked_grid(cells, xcols=XCOLS):
    base = base_grid(xcols)
    out = np.full_like(base, np.nan)
    for r, c in cells:
        out[r, c] = base[r, c]
    return out


def bilateral_grid():
    return masked_grid({(r, c) for r in range(4) for c in (0, 3)})


def shrink_bilateral(xyz, deficit_m):
    out = xyz.copy()
    for r in range(4):
        if np.isfinite(out[r, 0]).all() and np.isfinite(out[r, 3]).all():
            out[r, 0, 0] += deficit_m / 2
            out[r, 3, 0] -= deficit_m / 2
    return out


def pair_grid(pair, width_m, rows=range(4)):
    i, j = map(COLS.index, pair)
    out = np.full((4, 4, 3), np.nan)
    for r in rows:
        y = .001 * ROWS[r]
        out[r, i] = [-width_m / 2, y, .1]
        out[r, j] = [width_m / 2, y, .1]
    return out


def assert_missing(testcase, ref, cur):
    out = decide(ref, cur)
    testcase.assertEqual(out['action'], 'missing')
    testcase.assertFalse(out['usable'])
    testcase.assertIsNone(out['pair'])
    testcase.assertEqual(out['rows'], [])
    testcase.assertIsNone(out['e_out_mm'])
    testcase.assertIsNone(out['MAD_out_mm'])
    return out


class DecideTests(unittest.TestCase):
    def test_bilateral_priority_with_three_rows_despite_four_row_fallback(self):
        cells = ({(r, 0) for r in range(4)} |
                 {(r, 2) for r in range(4)} |
                 {(r, 3) for r in (1, 2, 3)})
        ref = cur = masked_grid(cells)
        out = decide(ref, cur)
        self.assertEqual(out['action'], 'in_band')
        self.assertTrue(out['usable'])
        self.assertEqual(list(out['pair']), [1, 22])
        self.assertEqual(out['rows'], [6, 8, 10])

    def test_asymmetric_tie_breaks_to_1_14_but_more_rows_prefer_9_22(self):
        tie_cells = ({(r, c) for r in (0, 1, 2) for c in (0, 2)} |
                     {(r, c) for r in (1, 2, 3) for c in (1, 3)})
        tie = masked_grid(tie_cells)
        out = decide(tie, tie)
        self.assertEqual(list(out['pair']), [1, 14])
        self.assertEqual(out['rows'], [4, 6, 8])

        compressed = np.array([-.0065, -.0055, .0055, .0065])
        more_cells = ({(r, c) for r in (0, 1, 2) for c in (0, 2)} |
                      {(r, c) for r in range(4) for c in (1, 3)})
        other = masked_grid(more_cells, compressed)
        out = decide(other, other)
        self.assertEqual(list(out['pair']), [9, 22])
        self.assertEqual(out['rows'], [4, 6, 8, 10])

    def test_paired_row_intersection_and_less_than_three_is_missing(self):
        three = masked_grid({(r, 0) for r in range(4)} |
                            {(r, 3) for r in (1, 2, 3)})
        out = decide(three, three)
        self.assertEqual(list(out['pair']), [1, 22])
        self.assertEqual(out['rows'], [6, 8, 10])

        two = masked_grid({(r, 0) for r in (0, 1, 2)} |
                          {(r, 3) for r in (1, 2, 3)})
        assert_missing(self, two, two)

    def test_shrinking_and_expanding_width_have_signed_actions(self):
        ref = bilateral_grid()
        narrower = shrink_bilateral(ref, .003)
        out = decide(ref, narrower)
        self.assertEqual(out['action'], 'would_pull')
        self.assertTrue(out['usable'])
        self.assertAlmostEqual(out['e_out_mm'], 3., delta=.01)
        self.assertAlmostEqual(out['MAD_out_mm'], 0., delta=.01)

        wider = shrink_bilateral(ref, -.003)
        out = decide(ref, wider)
        self.assertEqual(out['action'], 'overstretch_veto')
        self.assertTrue(out['usable'])
        self.assertAlmostEqual(out['e_out_mm'], -3., delta=.01)

    def test_row_to_row_mad_vetoes_inconsistent_width_change(self):
        ref = bilateral_grid()
        cur = ref.copy()
        for r, deficit_mm in enumerate((0., 1., 2., 3.)):
            deficit = deficit_mm / 1000
            cur[r, 0, 0] += deficit / 2
            cur[r, 3, 0] -= deficit / 2
        out = decide(ref, cur)
        self.assertEqual(out['action'], 'dispersion')
        self.assertFalse(out['usable'])
        self.assertAlmostEqual(out['MAD_out_mm'], 1., delta=.01)

    def test_pair_spacing_bounds_are_applied_in_reference_and_current(self):
        for pair, lower_mm, upper_mm in (((1, 14), 8., 18.), ((1, 22), 14., 28.)):
            for width_mm in (lower_mm, upper_mm):
                good = pair_grid(pair, width_mm / 1000)
                out = decide(good, good)
                self.assertEqual(out['action'], 'in_band')
                self.assertTrue(out['usable'])

            nominal_mm = 13. if pair == (1, 14) else 21.
            for bad_mm in (lower_mm - .1, upper_mm + .1):
                bad = pair_grid(pair, bad_mm / 1000)
                good = pair_grid(pair, nominal_mm / 1000)
                with self.subTest(pair=pair, bad_mm=bad_mm, side='reference'):
                    assert_missing(self, bad, good)
                with self.subTest(pair=pair, bad_mm=bad_mm, side='current'):
                    assert_missing(self, good, bad)


class LiftTests(unittest.TestCase):
    def fixture(self, visible_index=(0, 0), q=(180., 190.)):
        mask = np.ones((384, 384), dtype=np.int32)
        z = np.full((384, 384), .1, np.float32)
        xy = np.full((4, 4, 2), q, dtype=float)
        visible = np.zeros((4, 4), dtype=bool)
        visible[visible_index] = True
        return mask, z, xy, visible

    def test_signed_constant_depth_geometry_and_float64_output(self):
        mask, z, xy, visible = self.fixture()
        out = lift(mask, z, xy, K, visible)
        self.assertEqual(out.shape, (4, 4, 3))
        self.assertEqual(out.dtype, np.float64)
        np.testing.assert_allclose(out[0, 0], [.0023, .0003, .1], atol=1e-12)
        self.assertTrue(np.isnan(out[1:]).all())

    def test_occluded_centre_zero_depth_and_insufficient_support_are_invalid(self):
        mask, z, xy, visible = self.fixture()
        mask[190, 180] = 2
        out = lift(mask, z, xy, K, visible)
        self.assertTrue(np.isnan(out).all())

        mask, z, xy, visible = self.fixture()
        z[:] = 0
        out = lift(mask, z, xy, K, visible)
        self.assertTrue(np.isnan(out).all())

        mask, z, xy, visible = self.fixture()
        mask[:] = 0
        mask[188:191, 178:181] = 1
        out = lift(mask, z, xy, K, visible)
        self.assertTrue(np.isnan(out).all())

    def test_no_supported_local_plane_is_invalid(self):
        mask, z, xy, visible = self.fixture()
        yy, xx = np.indices(z.shape)
        z[:] = .04 + .008 * ((17*xx + 31*yy) % 97)
        out = lift(mask, z, xy, K, visible)
        self.assertTrue(np.isnan(out).all())


class TrackTests(unittest.TestCase):
    def fixture(self):
        yy, xx = np.indices((4, 4), dtype=float)
        refxy = np.stack((180. + xx * 3, 170. + yy * 3), axis=-1)
        refvis = np.ones((4, 4), dtype=bool)
        return refxy, refvis

    def test_consistent_forward_backward_cycle_tracks_shifted_points(self):
        refxy, refvis = self.fixture()
        curxy = refxy + np.array([2., 0.])
        curvis = refvis.copy()
        fwd = np.zeros((2, 96, 96))
        bwd = np.zeros((2, 96, 96))
        fwd[0] = 2.
        bwd[0] = -2.
        tracked, valid = track(refxy, curxy, fwd, bwd, refvis, curvis)
        np.testing.assert_allclose(tracked, curxy, atol=1e-12)
        self.assertTrue(valid.all())

    def test_missing_backward_cycle_makes_every_point_invalid(self):
        refxy, refvis = self.fixture()
        curxy = refxy + np.array([2., 0.])
        curvis = refvis.copy()
        fwd = np.zeros((2, 96, 96))
        bwd = np.zeros((2, 96, 96))
        fwd[0] = 2.
        tracked, valid = track(refxy, curxy, fwd, bwd, refvis, curvis)
        np.testing.assert_allclose(tracked, curxy, atol=1e-12)
        self.assertFalse(valid.any())


class OutboardNetworkTests(unittest.TestCase):
    def test_eval_forward_shapes_and_finite_outputs_without_gradients(self):
        torch.manual_seed(0)
        model = OutboardTrackerV1('main').eval()
        ref = torch.zeros(1, 4, 384, 384)
        cur = torch.zeros(1, 4, 384, 384)
        ref[:, :3] = torch.randn(1, 3, 384, 384)
        cur[:, :3] = torch.randn(1, 3, 384, 384)
        k = torch.tensor([[500., 500., 191.5, 191.5]])
        with torch.no_grad():
            out = model(ref, cur, k)
        self.assertEqual(set(out), {'mask', 'heat', 'visibility', 'forward', 'backward'})
        self.assertEqual(out['mask'].shape, (1, 3, 96, 96))
        self.assertEqual(out['heat'].shape, (1, 16, 96, 96))
        self.assertEqual(out['visibility'].shape, (1, 16))
        self.assertEqual(out['forward'].shape, (1, 2, 96, 96))
        self.assertEqual(out['backward'].shape, (1, 2, 96, 96))
        for value in out.values():
            self.assertTrue(torch.isfinite(value).all())


if __name__ == '__main__':
    unittest.main()
