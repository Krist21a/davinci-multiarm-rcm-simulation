"""Offline checks for the closure guard, pilot assignment and independent selection."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis')]
import run_bilateral_adaptive_v3 as trial
import verify_bilateral_adaptive_v2 as replay
import verify_bilateral_adaptive_v3 as audit


class AimGuard(unittest.TestCase):
    def plan(self, drift, incomplete):
        phases = ['preload']*128
        for i, row in enumerate((3, 5, 7, 9)):
            phases += ['align_'+str(row)]*(33 if i == 0 else 18)+['advance_'+str(row)]*15
            if not incomplete or row < 9:
                phases += ['cut_'+str(row)]*8+['review_'+str(row)]*30
        frames = [dict(phase=p) for p in phases]
        records = [dict(stage='active') for p in phases]
        records[356:356] = [dict(stage='settle')]*5
        nodes = np.zeros((len(records), 14, 24, 3))
        nodes[360, 8, 11, 2] = drift*.002
        return records, frames, nodes, incomplete

    def test_guard_uses_last_pause_frame_and_physical_units(self):
        checks = replay.closure_checks(*self.plan(.0559, True))
        self.assertEqual(len(checks), 4)
        self.assertEqual(checks[-1]['planned_frame'], 360)
        self.assertAlmostEqual(checks[-1]['drift_mm'], .0559)
        self.assertTrue(checks[-1]['stale'])

    def test_rejects_false_stop_and_stale_success(self):
        for distance, failed in [(.0499, True), (.0500, False), (.0559, False)]:
            with self.assertRaisesRegex(ValueError, 'closure guard'):
                replay.closure_checks(*self.plan(distance, failed))
        self.assertFalse(replay.closure_checks(*self.plan(.0499, False))[-1]['stale'])

    def test_rejects_missing_frames(self):
        records, frames, nodes, failed = self.plan(.0559, True)
        with self.assertRaises(ValueError):
            replay.closure_checks(records[:-1], frames, nodes, failed)
        frames[-1]['phase'] = 'cut_9'
        with self.assertRaises(ValueError):
            replay.closure_checks(records, frames, nodes, failed)

    def test_nonfinite_trajectory_does_not_pass(self):
        with self.assertRaisesRegex(ValueError, 'invalid diagonal'):
            replay.closure_checks(*self.plan(float('nan'), False))


class PairedPilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = trial.manifest()
        cls.study = cls.reg['study']

    def test_pilot_changes_only_closure_increments(self):
        parent = self.reg['parent']
        for name, slots in self.reg['slots'].items():
            batch = trial.slot_batch(self.reg, name)
            source = slots['source']
            expected = deepcopy(parent['previous']['screen']['cases'][source])
            self.assertEqual(batch['previous']['screen']['cases'][name], expected)
            cfg, old = batch['adaptation'], deepcopy(parent['adaptation'])
            if source != 'nominal':
                self.assertEqual(source, 'friction_040')
                old['tighten_rad'] = self.study['treatments'][name]['tighten_rad']
                old['coordination']['support_tighten_rad'] = self.study['treatments'][name]['support_tighten_rad']
            self.assertEqual(cfg, old)
        self.assertEqual(parent, trial.paired.manifest())

    def test_full_grid_has_no_slot_specific_policy(self):
        for name in self.study['treatments']:
            reg = trial.manifest(name)
            self.assertEqual(len(reg['slots']), 12)
            expected = trial.slot_batch(self.reg, name)['adaptation']
            for n in reg['slots']:
                b = trial.slot_batch(reg, n)
                self.assertEqual(b['adaptation'], expected)
                self.assertEqual(b['previous'], self.reg['parent']['previous'])

    def test_cannot_exceed_adjustment_bounds(self):
        for field, amount in [('tighten_rad', .0051), ('support_tighten_rad', .0041), ('tighten_rad', 0.)]:
            reg = deepcopy(self.reg)
            reg['study']['treatments']['half_both'][field] = amount
            with self.assertRaises(ValueError):
                trial.slot_batch(reg, 'half_both')

    def test_selects_only_a_finished_case_with_minimal_adjustment(self):
        rows = [dict(name=n, completed=True, replicated=n == 'nominal') for n in reversed(self.reg['slots'])]
        for expected in ('half_both', 'half_retry', 'half_support'):
            self.assertEqual(audit.select(self.study, rows), expected)
            next(r for r in rows if r['name'] == expected)['completed'] = False
        self.assertIsNone(audit.select(self.study, rows))

    def test_missing_duplicate_or_wrong_nominal_invalidates_selection(self):
        rows = [dict(name=n, completed=True, replicated=True) for n in self.reg['slots']]
        for invalid in (rows[:-1], rows + [rows[-1]], [dict(rows[0], replicated=False)]+rows[1:]):
            with self.assertRaises(ValueError):
                audit.select(self.study, invalid)

    def test_changed_evidence_before_correction_is_rejected(self):
        with tempfile.TemporaryDirectory() as location:
            folders = [Path(location)/tag for tag in ('a', 'b')]
            for f in folders:
                f.mkdir()
                for arm in ('psm1', 'psm3'):
                    for stage in ('entry', 'candidate_0'):
                        (f/f'{arm}_{stage}.npz').write_bytes(b'identical')
                np.savez(f/'setup.npz', nodes=np.arange(6), tcp=np.arange(6))
            audit.same_probe(*folders)
            np.savez(folders[0]/'setup.npz', nodes=np.arange(6), tcp=np.array([0, 1, 2, 4, 4, 5]))
            with self.assertRaisesRegex(ValueError, 'different probe'):
                audit.same_probe(*folders)


if __name__ == '__main__':
    unittest.main()
