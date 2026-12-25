"""Offline contracts for the v1 scaffold. No simulator or research data required."""

import inspect
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import fields
from io import StringIO

from davinci_rcm import __version__, cli
from davinci_rcm.sim import CoppeliaBackend, FakeBackend, SensorObservation, SimBackend

COMMANDS = ("teleop", "demo", "bench", "replay", "doctor")


class ScaffoldTests(unittest.TestCase):
    def help_output(self, *args):
        with redirect_stdout(StringIO()) as output, self.assertRaises(SystemExit) as exit_info:
            cli.main(args)
        self.assertEqual(exit_info.exception.code, 0)
        return output.getvalue()

    def test_help_and_version(self):
        self.assertEqual(self.help_output("--version").strip(), f"davinci {__version__}")
        overview = self.help_output("--help")
        for name in COMMANDS:
            with self.subTest(command=name):
                self.assertIn(name, overview)
                self.assertEqual("Placeholder" in self.help_output(name, "--help"),
                                 name not in ("bench", "doctor"))

    def test_placeholders_never_report_success(self):
        for name in ("teleop", "demo", "replay"):
            with self.subTest(command=name), redirect_stderr(StringIO()) as error:
                self.assertEqual(cli.main([name]), 1)
                self.assertIn("not implemented", error.getvalue())

    def test_observation_has_only_camera_and_encoder_fields(self):
        self.assertEqual(
            {field.name for field in fields(SensorObservation)},
            {"rgb", "depth_m", "joint_positions"},
        )

    def test_backend_contract_has_concrete_adapters(self):
        self.assertTrue(inspect.isabstract(SimBackend))
        for backend in (CoppeliaBackend, FakeBackend):
            with self.subTest(backend=backend):
                self.assertTrue(issubclass(backend, SimBackend))
                self.assertFalse(inspect.isabstract(backend))
