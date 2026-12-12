"""Phase 1 launcher contracts. No simulator sessions, mounts or installs."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import project
from data import zenodo_replay_manifest


class ProjectEntryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.local = self.root / "project.local.toml"
        self.env = patch.dict(os.environ, {"APPDATA": "parent"}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_no_file_inherits_environment(self):
        self.assertEqual(project.child_environment("sim-python", self.local), dict(os.environ))

    def test_sim_profile_only_reaches_explicit_child(self):
        self.local.write_text(f"simulator_appdata = '{self.root}'", encoding="utf-8-sig")
        sim = project.child_environment("sim-python", self.local)
        self.assertEqual(sim["APPDATA"], str(self.root))
        for task in ("test", "score", "report", "check-external"):
            self.assertEqual(project.child_environment(task, self.local)["APPDATA"], "parent")
        self.assertEqual(os.environ["APPDATA"], "parent")

    def test_environment_precedence_and_legacy_settings(self):
        self.local.write_text("simulator_appdata = 'relative'\n"
                              f"external_root = '{self.root}'\nlua_library = '{self.root / 'lua.dll'}'")
        os.environ["DAVINCI_SIM_APPDATA"] = str(self.root)
        self.assertEqual(project.child_environment("sim-python", self.local)["APPDATA"], str(self.root))
        self.assertNotIn("DAVINCI_M5_LEARN", project.child_environment("sim-python", self.local))
        env = project.child_environment("test", self.local)
        self.assertEqual(env["LUA_LIBRARY"], str(self.root / "lua.dll"))
        self.assertEqual(env["DAVINCI_M5_LEARN"], str(self.root))

    def test_unusable_profiles_refused_before_dispatch(self):
        for text in ["wrong_key = 1", "simulator_appdata = 1", "simulator_appdata = 'relative'",
                     f"simulator_appdata = '{self.root / 'absent'}'"]:
            self.local.write_text(text)
            with self.subTest(config=text), self.assertRaises(ValueError):
                project.child_environment("sim-python", self.local)

    def test_sim_command_requires_explicit_arguments_and_passes_exit_code(self):
        with patch.object(project, "child_environment", return_value={"APPDATA": str(self.root)}), \
                patch.object(project.subprocess, "run") as run:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                project.main(["sim-python", "--"])
            run.assert_not_called()
            run.return_value.returncode = 7
            self.assertEqual(project.main(["sim-python", "--", "path with spaces.py", "--help"]), 7)
            run.assert_called_once_with([sys.executable, "-B", "path with spaces.py", "--help"],
                                        env={"APPDATA": str(self.root)})

    def test_default_reports_are_distinct_and_strict_flags_survive(self):
        with patch.object(project, "child_environment", return_value={}), \
                patch.object(project.subprocess, "run") as run:
            run.return_value.returncode = 1
            for _ in range(2):
                self.assertEqual(project.main(["test", "--require-data", "--require-external"]), 1)
            commands = [c.args[0] for c in run.call_args_list]
            for cmd in commands:
                self.assertEqual(cmd[3:6], ["run", "offline", "--out"])
                self.assertTrue(Path(cmd[6]).is_absolute())
                self.assertEqual(cmd[7:], ["--require-data", "--require-external"])
            self.assertNotEqual(commands[0][6], commands[1][6])

    def test_setup_does_not_change_existing_environment(self):
        with patch.object(project, "VENV", self.root), patch.object(project, "PYTHON", Path(sys.executable)), \
                patch.object(project, "verify_install") as verify, patch.object(subprocess, "run") as run:
            self.assertEqual(project.setup(), 0)
            verify.assert_called_once_with(Path(sys.executable))
            run.assert_not_called()

    def test_replay_preflight_checks_frozen_sources_and_receipts(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(project.main(["check-replay"]), 0)
        result = json.loads(out.getvalue())
        self.assertEqual(result["receipts"], 52)
        self.assertGreater(result["verified_source_pins"], 0)
        self.assertFalse(result["raw_arrays_checked"])

    def test_replay_preflight_lists_all_drifted_sources(self):
        with patch.object(project, "ROOT", self.root), self.assertRaises(ValueError) as exc:
            project.check_replay()
        self.assertIn("marked_hinge_sim_lane.py", str(exc.exception))
        self.assertIn("capture_m5_v3_sensor_reference_v1.py", str(exc.exception))

    def test_restore_is_block_scoped_and_refuses_to_replace_changes(self):
        archive = self.root / "small.zip"
        names = [f"validation/task/m7_marked_hinge_v1/b{i:02d}_fixed/a.npz" for i in (0, 11)]
        with zipfile.ZipFile(archive, "w") as bundle:
            for name in names:
                bundle.writestr(name, b"frame")
        files = {name: dict(sha256=hashlib.sha256(b"frame").hexdigest(), bundle="m7-marked-replay-public")
                 for name in names}
        with patch.object(project, "ROOT", self.root), \
                patch.object(zenodo_replay_manifest, "public_manifest", return_value=dict(files=files)), \
                patch.object(project, "M7_ZIP_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest()), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            project.restore_block(archive, 11)
            project.restore_block(archive, 11)
            self.assertEqual([json.loads(x)["restored"] for x in output.getvalue().splitlines()], [1, 0])
            self.assertFalse((self.root / names[0]).exists())
            existing = self.root / names[1]
            self.assertEqual(existing.read_bytes(), b"frame")
            existing.write_bytes(b"local")
            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                project.restore_block(archive, 11)
            self.assertEqual(existing.read_bytes(), b"local")

    def test_invalid_archive_or_block_creates_no_output(self):
        archive = self.root / "wrong.zip"
        archive.write_bytes(b"invalid")
        with patch.object(project, "ROOT", self.root):
            with self.assertRaisesRegex(ValueError, "archive SHA-256"):
                project.restore_block(archive, 11)
            with self.assertRaisesRegex(ValueError, "outside registered schedule"):
                project.restore_block(archive, 13)
            self.assertFalse((self.root / "validation").exists())


if __name__ == "__main__":
    unittest.main()
