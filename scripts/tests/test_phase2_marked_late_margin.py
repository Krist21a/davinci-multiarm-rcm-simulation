"""Contracts for the offline Phase 2 study. No raw arrays or simulator required."""
import importlib.util
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "phase2_marked_late_margin", ROOT / "scripts/analysis/phase2_marked_late_margin.py")
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def example(bank, tip):
    return dict(bank_mm=bank, tip_mm=tip, total_mm=bank + tip, outer_to_center_mm=bank,
                raw_station_mm=0., inverse_mm=0., construction_mm=0.)


class LateMarginTests(unittest.TestCase):
    def test_crossing_and_equality(self):
        def classify(row):
            return study.classify(row, 0.0625, 1e-9)

        self.assertEqual(classify(example(0.125, -0.0625)), dict(offset=True, exceeds=False))
        self.assertEqual(classify(example(0.0625, 0.)), dict(offset=False, exceeds=False))
        self.assertEqual(classify(example(0.125, -0.01)), dict(offset=False, exceeds=True))
        self.assertEqual(classify(example(-0.1, 0.2)), dict(offset=False, exceeds=True))

    def test_invalid_or_unbalanced_terms_stop_the_analysis(self):
        for key in ("construction_mm", "total_mm", "tip_mm"):
            for value in (1.0, float("nan"), float("inf")):
                row = example(0.14, -0.08)
                row[key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    study.classify(row, 0.07, 1e-9)

    def test_selection_keeps_all_estimates_and_requires_score_and_sidecar(self):
        run = dict(captures={"early": dict(work_prefix=5, work_estimate={}),
                             "refusal": dict(work_prefix=6, work_estimate=None),
                             "late": dict(work_prefix=6, work_estimate={})},
                   scoring_sidecars={"late": {}})
        judge = dict(late_optimism_mm={"late": 0.1})
        self.assertEqual(study.census(run, judge), ["late"])
        with self.assertRaisesRegex(ValueError, "census"):
            study.census(run, dict(late_optimism_mm={}))
        run["scoring_sidecars"].clear()
        with self.assertRaisesRegex(ValueError, "geometry"):
            study.census(run, judge)

    def test_empty_slots_and_exact_duplicates_are_accounted_for(self):
        def slot(key, prefix):
            rows = [] if prefix is None else [
                dict(slot=key, frame_sha256="f", sidecar_sha256="s", prefix_mm=prefix,
                     offset=True, exceeds=False)]
            return dict(study="M7", case="relax_large", slot=key, rows=rows)

        slots = [slot("a", 6), slot("b", 6), slot("c", 8), slot("d", None)]
        summary = study.summarize(slots)
        self.assertEqual(summary["frames"], 3)
        self.assertEqual(summary["offset_slots"], ["a", "b", "c"])
        self.assertEqual(summary["distinct_input_pairs"], 2)
        self.assertEqual(summary["distinct_offset_pairs"], 2)
        self.assertEqual(summary["by_case"][0]["no_late_estimate"], 1)
        self.assertEqual([g["frames"] for g in summary["by_prefix"]], [2, 1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            study.summarize(slots + [slots[0]])

    def test_plan_binds_reference_and_will_not_accept_rewritten_threshold(self):
        plan = study.protocol()
        self.assertEqual(plan["margin_m"], 0.000070)
        self.assertFalse(plan["limits"]["confirmation_authorized"])
        with tempfile.TemporaryDirectory() as d:
            modified = Path(d) / "changed.json"
            modified.write_text(json.dumps(dict(plan, margin_m=0.00008)), encoding="utf8")
            with patch.object(study, "PLAN", modified), self.assertRaisesRegex(ValueError, "revision"):
                study.protocol()

    def test_zip_and_member_integrity_without_extraction_or_local_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            payload = io.BytesIO()
            np.savez(payload, sample=np.array([123]))
            member = dict(file="f.npz", sha256=hashlib.sha256(payload.getvalue()).hexdigest())
            path = folder / "archive.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("x/f.npz", payload.getvalue())
            with patch.object(study, "ROOT", folder), study.ExitStack() as stack:
                pins = {"x": (path.name, study.sha(path))}
                with patch.object(study, "ARCHIVES", pins):
                    archive = study.open_archives(folder, stack)["x"]
                with study.load_frame(folder / "x", member, archive) as frame:
                    self.assertEqual(frame["sample"].item(), 123)
                self.assertFalse((folder / "x").exists())
                with self.assertRaisesRegex(ValueError, "unbound NPZ"):
                    study.load_frame(folder / "x", dict(member, sha256="changed"), archive)
                (folder / "local.npz").write_bytes(payload.getvalue())
                with self.assertRaises(KeyError):
                    study.load_frame(folder, dict(member, file="local.npz"), archive)
                with patch.object(study, "ARCHIVES", {"x": (path.name, "changed")}):
                    with self.assertRaisesRegex(ValueError, "wrong ZIP"):
                        study.open_archives(folder, stack)

    def test_archived_summary_matches_all_bound_slot_scores_without_raw_arrays(self):
        result = json.loads((study.TASK / (study.STUDY + ".json")).read_bytes())
        self.assertEqual(result["protocol_sha256"], study.PLAN_SHA)
        self.assertEqual(result["script_sha256"], study.sha(Path(study.__file__)))
        self.assertEqual(result["public_summary"], study.summarize(result["slots"]))
        plan = study.protocol()
        self.assertEqual(result["limits"], plan["limits"])
        self.assertEqual(result["margin_mm"], 1000 * plan["margin_m"])
        self.assertEqual(len(result["slots"]), 54)
        for slot in result["slots"]:
            root = study.TASK / slot["slot"]
            is_m6 = slot["study"] == study.M6
            record = root / ("decision.json" if is_m6 else "receipt.json")
            self.assertEqual(study.sha(record), slot["decision_or_receipt_sha256"])
            judge = json.loads(record.read_bytes())
            if not is_m6:
                judge = judge["result"]["controller"]
            self.assertEqual(judge["run_sha256"], slot["run_sha256"])
            scores = judge["late_optimism_mm"]
            self.assertEqual(sorted(scores), [r["frame"] for r in slot["rows"]])
            for row in slot["rows"]:
                self.assertEqual(row["slot"], slot["slot"])
                self.assertLess(abs(row["total_mm"] - scores[row["frame"]]), plan["agreement_mm"])
                flags = study.classify(row, result["margin_mm"], plan["agreement_mm"])
                self.assertEqual(flags, {k: row[k] for k in flags})

    def test_write_once_and_archived_run_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            existing = Path(d) / "preserve.json"
            existing.write_text("keep", encoding="utf8")
            paths = [existing, study.TASK / study.M7 / "new.json", Path(d) / "wrong.npz"]
            for path in paths:
                with patch.object(sys, "argv", ["diagnose", "--out", str(path)]), \
                        patch.object(study, "build") as build, patch("sys.stderr"), self.assertRaises(SystemExit):
                    study.main()
                build.assert_not_called()
            self.assertEqual(existing.read_text(encoding="utf8"), "keep")


if __name__ == "__main__":
    unittest.main()
