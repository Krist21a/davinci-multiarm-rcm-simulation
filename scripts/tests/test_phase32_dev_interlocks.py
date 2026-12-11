"""Exercise the development ledger with a fake dispatch only. Never open a sim lane."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts/task"))
import phase32_traction_dev as dev


class Ledger(unittest.TestCase):
    def batch(self, error=None, wins=(), changed=()):
        blocks = [dict(case=dev.CASE, arms=[dev.ARM], seed=i) for i in range(6)]
        plan = dict(id=dev.NAME)
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            out, cfg = Path(tmp)/"fake", Path(tmp)/"plan.json"
            dev.write(cfg, plan)
            stack.enter_context(redirect_stdout(StringIO()))
            stack.enter_context(patch.multiple(dev, OUT=out, PLAN=cfg))
            stack.enter_context(patch.object(dev, "preflight", return_value=(blocks, {}, {})))
            stack.enter_context(patch.object(dev, "paths_free", return_value={"local": True}))
            stack.enter_context(patch.object(dev.shutil, "disk_usage", return_value=type("Disk", (), {"free":20*1024**3})))
            # Retain real exclusive writes and hashes of the fake plan and ledger.
            stack.enter_context(patch.object(dev.m7, "sha", return_value="fake-asset-pin"))
            started = []

            def fake_slot(i, arm, port):
                slip = dev.load(out/f"d{i:02d}_debit.json")
                self.assertEqual(slip["index"], i)
                self.assertEqual(slip["registration_sha256"], dev.sha(out/"registration.json"))
                self.assertEqual(i, len(started))
                started.append(i)
                (out/f"d{i:02d}_candidate").mkdir()
                return True

            def fake_summary(root, block, ref, tc):
                if error:
                    raise error
                i = block["index"]
                return dict(success=i in wins, reduced_third=i in changed, reason=None, band="fake")

            stack.enter_context(patch.object(dev.m7, "variant", return_value=fake_slot))
            stack.enter_context(patch.object(dev, "summarize", side_effect=fake_summary))
            dev.run()
            dec = dev.load(out/"decision.json")
            self.assertEqual(dec["debited"], started)
            with self.assertRaises(FileExistsError):
                dev.run()
            self.assertFalse(dec["confirmation_authorized"])
            return dec

    def test_failed_slot_debited_and_never_replaced(self):
        d = self.batch(error=ValueError("synthetic bad receipt"))
        self.assertEqual((d["status"], d["debited"], d["unstarted"]), ("INCOMPLETE", [0], list(range(1, 6))))

    def test_safety_fault_stops_all_other_slots(self):
        d = self.batch(error=dev.SafetyStop("synthetic false target"))
        self.assertEqual((d["status"], d["audited_slots"], len(d["unstarted"])), ("SAFETY_FAILED", 0, 5))

    def test_candidate_exercise_required_on_a_success(self):
        d = self.batch(wins=(0, 1), changed=(2,))
        self.assertEqual((d["status"], d["audited_slots"]), ("DEVELOPMENT_NOT_QUALIFIED", 6))
        d = self.batch(wins=(0, 1), changed=(1,))
        self.assertEqual((d["status"], d["completions_with_reduced_third"]), ("DEVELOPMENT_QUALIFIED", 1))
