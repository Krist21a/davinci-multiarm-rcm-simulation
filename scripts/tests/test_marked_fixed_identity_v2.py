"""Counter evidence survives a failed acquisition, and is on disk before comparison."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "task"))
import marked_fixed_identity_v2 as v2
from marked_policy_v1 import Cue


class CounterJournalTests(unittest.TestCase):
    def check_slot(self, fails):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            slot = "b00_fixed"
            adapter = v2.PolicyAdapter(v2.FixedPolicy())
            v2.frozen.write(out / (slot + "_debit.json"), {"block": 0})

            def dispatch(i, arm, port):
                if fails:
                    raise RuntimeError("startup fault")
                (out / slot).mkdir()
                adapter.port_bindings = 1
                adapter.request(Cue.REQUIRED_VIEW)
                v2.frozen.write(out / slot / "receipt.json", {"test": True})
                return True

            with patch.object(v2.frozen, "variant", return_value=dispatch):
                if fails:
                    with self.assertRaisesRegex(RuntimeError, "startup fault"):
                        v2.run_slot(out, slot, 0, 24780, adapter)
                else:
                    stored = v2.run_slot(out, slot, 0, 24780, adapter)
                    adapter.calls.clear()
                    self.assertEqual(stored.calls["required_view"], 1)
            counter = json.loads((out / (slot + "_counters.json")).read_bytes())
            self.assertEqual(counter["port_bindings"], int(not fails))
            self.assertEqual(counter["calls"], dict(tracking=0, required_view=int(not fails), support_deficit=0))
            self.assertEqual(counter["fresh_receipt_sha256"],
                             None if fails else v2.frozen.sha(out / slot / "receipt.json"))
            self.assertEqual(counter["debit_sha256"], v2.frozen.sha(out / (slot + "_debit.json")))

    def test_counter_before_compare(self):
        self.check_slot(False)

    def test_failure_journal(self):
        self.check_slot(True)
