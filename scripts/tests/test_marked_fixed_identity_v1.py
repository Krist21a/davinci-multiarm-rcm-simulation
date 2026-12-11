"""Identity projections and pre-launch budget debit; no real scene or port."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "task"))
import marked_fixed_identity_v1 as study


class FixedIdentityTests(unittest.TestCase):
    def test_uuid_is_not_a_trajectory_but_observations_and_command_order_are(self):
        run = dict(run_id="one", registration_sha256="plan", moves=[0, 1],
                   captures={"001_work": {"sha256": "frame"}})
        key = lambda r: study.digest(study.trajectory(r))
        self.assertEqual(key(run), key(dict(run, run_id="two")))
        for change in (dict(moves=[1, 0]), dict(captures={}), dict(registration_sha256="other"),
                       dict(unknown_new_field=False)):
            self.assertNotEqual(key(run), key(dict(run, **change)))

    def test_receipt_binding_checked_before_normalization(self):
        cleanup = dict(pid=7, ports_free=True, exited=True, ports=[24780, 24800])
        rc = dict(cleanup=cleanup.copy(), result=dict(simulation_cleanup=cleanup.copy(), run_sha256="r1",
                  controller=dict(run_sha256="r1", gates={"mechanics": True})))
        other = deepcopy(rc)
        other["cleanup"]["pid"] = other["result"]["simulation_cleanup"]["pid"] = 8
        other["result"]["run_sha256"] = other["result"]["controller"]["run_sha256"] = "r2"
        self.assertEqual(study.normalized_receipt(rc, "r1"), study.normalized_receipt(other, "r2"))
        other["result"]["controller"]["gates"]["mechanics"] = False
        self.assertNotEqual(study.normalized_receipt(rc, "r1"), study.normalized_receipt(other, "r2"))
        with self.assertRaisesRegex(ValueError, "wrong run"):
            study.normalized_receipt(other, "r1")

    def test_failed_launch_is_debited_and_cannot_dispatch_again(self):
        blocks = [dict(case="nominal", arms=["fixed"], seed=None)] * 13
        with TemporaryDirectory() as scratch:
            out = Path(scratch) / "study"
            calls = []

            def refused(i, arm, port):
                self.assertTrue((out / "b00_fixed_debit.json").exists())
                calls.append((i, arm))
                return False

            with (patch.object(study, "OUT", out),
                  patch.object(study, "reference", return_value=({"receipts": {"b00_fixed": "pin"}}, blocks)),
                  patch.object(study.shutil, "disk_usage", return_value=type("Disk", (), {"free": 20 * 1024**3})()),
                  patch.object(study.frozen.lane, "listening", return_value=False),
                  patch.object(study.frozen, "variant", return_value=refused)):
                # This test may be discovered by plain unittest without -B.
                with patch.object(study, "sys", wraps=sys) as system:
                    system.flags.dont_write_bytecode = True
                    self.assertEqual(study.execute(), 1)
                    with self.assertRaises(FileExistsError):
                        study.execute()
            decision = json.loads((out / "decision.json").read_bytes())
            self.assertEqual(calls, [(0, "fixed")])
            self.assertEqual(decision["status"], "INCOMPLETE")
            self.assertEqual(decision["debited"], [0])
            self.assertEqual(decision["unstarted"], list(range(1, 13)))
