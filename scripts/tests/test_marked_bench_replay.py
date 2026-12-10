"""Git-only contract of the public receipt report; no simulation or raw files."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import marked_bench_replay as bench


class MarkedReplayTests(unittest.TestCase):
    def test_report_retains_nominal_but_excludes_it_from_pairs(self):
        report = bench.report()
        self.assertEqual(report["mode"], "archived_receipts_only")
        self.assertEqual(report["scored_slots"], 52)
        self.assertEqual(report["by_case"]["nominal"]["both"], dict(verified_done=1, scored=1))
        self.assertEqual(report["by_case"]["view_bias"]["fixed"], dict(verified_done=3, scored=3))
        self.assertEqual(report["by_case"]["occlusion_persistent"]["both"], dict(verified_done=0, scored=3))
        self.assertEqual(report["disturbed_both_vs_fixed"], dict(win=0, tie=11, loss=1))

    def test_refuses_modified_receipt_before_using_its_success(self):
        delivery, _, pin = bench.registration()
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "b00_fixed"
            folder.mkdir()
            rc = bench.receipt(delivery, pin, 0, "fixed")
            rc["result"]["common_success"] = False
            (folder / "receipt.json").write_text(json.dumps(rc), encoding="ascii")
            with patch.object(bench, "OUT", Path(temp)), self.assertRaisesRegex(ValueError, "SHA-256"):
                bench.receipt(delivery, pin, 0, "fixed")

    def test_unregistered_block_is_not_dispatched(self):
        for n in (-1, len(bench.list_blocks())):
            with self.subTest(block=n), self.assertRaisesRegex(ValueError, "registered schedule"):
                bench.score_block(n)
