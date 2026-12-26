"""Geometry and command-line checks that do not need the GPU extra."""

import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

from davinci_rcm import cli
from davinci_rcm.sim.chole.membrane import BUNDLES, ROWS, Membrane
from davinci_rcm.sim.chole.serosa import NU, NV, detail
from davinci_rcm.sim.chole.tissue import template


class CholeTests(unittest.TestCase):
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
