"""Geometry and command-line checks that do not need the GPU extra."""

import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

from davinci_rcm import cli
from davinci_rcm.sim.backend import SensorObservation
from davinci_rcm.sim.chole.lens import ScopeResponse, glass_map
from davinci_rcm.sim.chole.membrane import BUNDLES, ROWS, Membrane
from davinci_rcm.sim.chole.serosa import NU, NV, detail
from davinci_rcm.sim.chole.tissue import template


class CholeTests(unittest.TestCase):
    def test_contact_crests_follow_both_rails_and_skip_voids(self):
        from davinci_rcm.sim.chole.bite import profiles

        for first in ("049", "172"):
            surfaces = profiles((first, "183", "093")).reshape(4, 288, 161, 4)
            for leaf in surfaces:
                inner, _, _, crown = leaf.transpose(2, 0, 1)
                solid = inner > -7.0
                np.testing.assert_array_equal(crown[~solid], 0.0)
                self.assertTrue(np.all((0.0 <= crown) & (crown <= 1.0)))
                self.assertGreater(np.count_nonzero(crown > 0.43), 500)
                self.assertLess(np.mean(inner[crown > 0.43]), np.mean(inner[solid & (crown == 0)]))

    def test_breathing_is_smooth_asymmetric_and_bounded(self):
        from davinci_rcm.sim.chole.tissue import respiration

        z = np.array([respiration(i) for i in range(144 * 6)])
        self.assertEqual(z[0], 0.0)
        self.assertGreaterEqual(z.min(), 0.0)
        self.assertLess(z.max(), 0.61)
        self.assertLess(np.abs(np.diff(z)).max(), 0.018)
        first, second = z[:144], z[144:288]
        self.assertGreater(first.max(), 0.5)
        self.assertLess(first.argmax(), 65)
        self.assertGreater(np.max(abs(first - second)), 0.01)

    def test_readback_reuses_only_full_immutable_buffers(self):
        rgb_bytes = bytes(range(18))
        depth_bytes = np.arange(6, dtype="f4").tobytes()
        rgb = np.ndarray((2, 3, 3), dtype="u1", buffer=rgb_bytes)
        z = np.ndarray((2, 3), dtype="f4", buffer=depth_bytes)
        joints = np.zeros(48)
        view = SensorObservation(rgb, z, joints)
        self.assertIs(view.rgb.base, rgb_bytes)
        self.assertIs(view.depth_m.base, depth_bytes)
        self.assertIsNot(view.rgb, rgb)
        for arr in (view.rgb, view.depth_m, view.joint_positions):
            with self.assertRaises(ValueError):
                arr.flags.writeable = True
        # A caller can reset flags or edit an underlying bytearray later.
        mutable = bytearray(rgb_bytes)
        p = np.ndarray(rgb.shape, dtype="u1", buffer=mutable)
        p.flags.writeable = False
        cropped = SensorObservation(p, z[:, ::-1], joints)
        mutable[0] = 255
        joints[1] = 4
        self.assertEqual(cropped.rgb[0, 0, 0], 0)
        self.assertEqual(cropped.joint_positions[1], 0)
        np.testing.assert_array_equal(cropped.depth_m, z[:, ::-1])
        larger = bytes([9]) + rgb_bytes
        part = np.ndarray(rgb.shape, dtype="u1", buffer=larger, offset=1)
        np.testing.assert_array_equal(SensorObservation(part, z, joints).rgb, rgb)

    def test_invalid_readbacks_still_rejected(self):
        for value in (-0.01, -np.inf, np.inf, np.nan):
            depth = np.array([[0.1, value]], dtype="f4")
            with self.subTest(value=value), self.assertRaises(ValueError):
                SensorObservation(np.zeros((1, 2, 3), "u1"), depth, np.zeros(48))
        with self.assertRaises(ValueError):
            SensorObservation(np.zeros((1, 2, 3), "u1"), np.ones((1, 2), "f4"), np.array([np.nan]))

    def test_scope_evaporation_and_exposure(self):
        lens = ScopeResponse()
        for _ in range(30):
            lens.step(1.0, False)
        self.assertEqual((lens.haze, lens.film, lens.gain), (0.0, 0.0, 1.0))
        lens.step(2.0, True)
        self.assertTrue(0.78 < lens.gain < 1.0)
        self.assertTrue(0 < lens.film < lens.haze < 1.0)
        for _ in range(80):
            lens.step(2.0, True)
        self.assertTrue(0.5 < lens.film < 1.0)
        for _ in range(60):
            lens.step(1.0, False)
        self.assertLess(lens.haze, 0.03)
        self.assertGreater(lens.film, 0.28)
        for _ in range(1100):
            lens.step(1.0, False)
        self.assertAlmostEqual(lens.gain, 1.0)
        self.assertEqual((lens.film, lens.haze, lens.drain), (0.0, 0.0, 0.0))

    def test_glass_relief_is_concentrated_near_rim(self):
        glass = glass_map()
        self.assertTrue(np.isfinite(glass).all())
        self.assertGreater(glass[..., 2].max(), 0.6)
        self.assertLess(glass[170:260, 310:440, 2].max(), 0.01)

    def test_optional_dependencies_and_backend_selection(self):
        for args, message in [
            (["--backend", "chole"], ".[chole]"),
            (["--kit", "hook"], "--backend chole"),
            (["--backend", "chole", "--offline"], "local Web UI"),
        ]:
            with self.subTest(args=args), patch.object(cli, "find_spec", return_value=None):
                err = io.StringIO()
                with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
                    cli.main(["teleop", *args])
                self.assertEqual(stop.exception.code, 2)
                self.assertIn(message, err.getvalue())

    def test_embedded_surface_and_asset_loading(self):
        mesh = template()
        self.assertEqual(mesh["t"].shape, (4680, 4))
        self.assertGreater(mesh["vol"].min(), 0)
        self.assertEqual(len(mesh["rest"]), ROWS * BUNDLES)
        offset, fat = detail()
        self.assertEqual(fat.shape, (NU, NV))
        self.assertGreater(fat.max(), 0.8)
        grid = offset.reshape(NU, NV, 3)
        np.testing.assert_allclose(grid[:, 0], grid[:, -1], atol=1e-6)
        np.testing.assert_array_equal(grid[[0, -1]], 0.0)

    def test_cut_does_not_reconnect_neighboring_faces(self):
        sheet = Membrane()
        state = np.zeros(ROWS * BUNDLES, "i4")
        cracks = np.zeros((len(state), 4), "f4")
        i = sheet.ends[1, 12]
        state[i] = 1
        sheet.advance(state, cracks)
        self.assertFalse(sheet.faces[1, 11:13].any())
        self.assertTrue(sheet.faces[[0, 2]].all())
        survivors = sheet.faces.copy()
        state[i + ROWS] = 2
        sheet.advance(state, cracks)
        self.assertFalse((~survivors & sheet.faces).any())
        self.assertTrue(Membrane().faces.all())
