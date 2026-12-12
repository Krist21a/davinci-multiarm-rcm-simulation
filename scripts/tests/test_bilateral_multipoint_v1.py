"""Offline tests for Phase 2.8. No live simulator or raw comparison directory required."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis')]
import bilateral_multipoint_policy as policy
import run_bilateral_multipoint_v1 as run
import verify_bilateral_multipoint_v1 as audit

BATCH = run.manifest()
U, V, W = np.eye(3)
SPEC = BATCH['extension']


class Registry(unittest.TestCase):
    def test_identical_inputs_and_no_extra_attempts(self):
        original = run.combined.manifest()
        self.assertEqual({k:BATCH[k] for k in original}, original)
        self.assertCountEqual(BATCH['order'], list(original['cases']))
        self.assertEqual(len(BATCH['order']), 20)
        self.assertEqual(SPEC['minimum_deep'], 2)
        self.assertEqual(SPEC['fallback_depth_mm'], 3.2)

    def test_unpinned_parent_cannot_run(self):
        bad = deepcopy(run.combined.manifest())
        bad['cases']['t50_f40_d250_plus']['friction'] = .95
        with patch.object(run.combined, 'manifest', return_value=bad):
            with self.assertRaisesRegex(ValueError, 'collection source drift'):
                run.manifest()


class Signals(unittest.TestCase):
    def flags(self, drift=.15, depth=2.5, retained=3, present=True):
        health = dict(drift_mm=drift, deepest_mm=depth, retained=list(range(retained)))
        return policy.flags(health, [1] if present else [], dict(minimum_nodes=3, slip_mm=.15), 2.5)

    def test_lost_does_not_imply_slip(self):
        self.assertEqual(self.flags(.50, 0., 0, False), dict(lost=True, weak=False, slip=False))

    def test_thresholds_and_compound_fault(self):
        self.assertEqual(self.flags(), dict(lost=False, weak=False, slip=True))
        self.assertFalse(any(self.flags(.1499).values()))
        for flags in (self.flags(depth=2.49), self.flags(retained=2)):
            self.assertEqual(flags, dict(lost=False, weak=True, slip=True))
        for drift in (-.01, np.nan, np.inf):
            with self.assertRaises(ValueError):
                self.flags(drift)

    def test_cannot_relabel_or_hide_compound_signal(self):
        h = dict(state='weak', retained=[1, 2, 3], drift_mm=.4, deepest_mm=2.)
        event = dict(frame=0, arm='psm1', primary='weak', signals=self.flags(.4, 2.))
        data = dict(monitor=[dict(stage='alarm', contacts=dict(psm1=[1, 2, 3]), health=dict(psm1=h))],
                    multipoint=dict(alarms=[event]))
        self.assertEqual(audit.alarm_flags(data), [event])
        event['signals']['slip'] = False
        with self.assertRaisesRegex(ValueError, 'simultaneous'):
            audit.alarm_flags(data)
        h['state'] = 'slip'
        with self.assertRaisesRegex(ValueError, 'primary alarm'):
            audit.alarm_flags(data)


def sheet():
    nodes = np.zeros((14, 24, 3))
    nodes[:, :, 1] = np.arange(14)[:, None]*.001
    return nodes


class ContactGeometry(unittest.TestCase):
    def test_depth_uses_deformed_material_edge_and_unique_ids(self):
        xyz = sheet()
        xyz[1, 0, 0] = .001
        xyz[1, 1:4, 0] = [.00349, .0035, .0036]
        contacts = [dict(node=i) for i in (27, 26, 25)]
        self.assertEqual(policy.deep_ids(xyz, contacts, U, V, 2.5), [26, 27])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            policy.deep_ids(xyz, contacts*2, U, V, 2.5)

    def plan(self, xs, half_gap=.0001):
        xyz = sheet()
        xyz[6, 1:len(xs)+1, 0] = xs
        xyz[6, 1:len(xs)+1, 1] = .0065
        grip = dict(arms=dict(psm1=dict(depth_mm=3.6, shift_mm=0.)), layer_m=.0005)
        meshes = dict(tcp=np.eye(3, 4))
        for key, h in zip(policy.FACES, (half_gap, -half_gap)):
            meshes[key] = np.array([[x, h, z] for x in (-.00014, .00014) for z in (-.001, .001)])
            meshes[key+'_faces'] = np.array([[0, 1, 2], [1, 2, 3]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'jaw.npz'
            np.savez(path, **meshes)
            measured = policy.candidates(xyz, U, V, grip, SPEC, 2.5, path)
            self.assertEqual(measured, audit.reentry_plan(path, xyz, U, V, grip, SPEC))
        return measured

    def test_only_move_when_two_deep_points_become_possible(self):
        rec = self.plan([.00318, .00325, .0036])
        self.assertEqual(rec['current_ids'], [147])
        self.assertEqual(rec['alternative_ids'], [145, 146])
        self.assertEqual(rec['selected_mm'], 3.2)
        self.assertEqual(self.plan([.00318, .0036])['selected_mm'], 3.6)
        self.assertEqual(self.plan([.00318, .00325, .0036, .00365])['selected_mm'], 3.6)

    def test_open_and_inverted_surfaces_do_not_count(self):
        for h in (0., -.0001, .00025, .0003):
            rec = self.plan([.00318, .00325], h)
            self.assertEqual(rec['alternative_ids'], [])
            self.assertEqual(rec['selected_mm'], 3.6)

    def test_continuous_depth_counts_do_not_confuse_changing_ids(self):
        xyz = np.stack([sheet()]*3)
        xyz[:, 1, 1:4, 0] = [[.003, .003, .003], [.003, .001, .001], [.003, .003, .003]]
        xyz[:, 1, -1, 0] = .006
        xyz[:, 1, 4:7, 0] = .003
        rows = [dict(stage='active', step_before=t, contacts={
            a:[dict(node=i, upper=.0011, lower=.0009) for i in ids]
            for a, ids in [('psm1', (25, 26, 27)), ('psm3', (28, 29, 30))]}) for t in range(3)]
        d = dict(events=[], monitor=rows, grip=dict(layer_m=.0005))
        d['tracking'] = [dict(phase=phase) for phase in ('cut_7', 'review_7', 'align_9')]
        poses = np.tile(np.eye(3, 4), (3, 2, 1, 1))
        surfaces = dict(tcp=poses[0, 0])
        for key, h in zip(policy.FACES, (.0011, .0009)):
            surfaces[key] = np.array([[0, h, -.01], [0, h, .01], [.01, h, 0]])
            surfaces[key+'_faces'] = np.array([[0, 1, 2]])
        with tempfile.TemporaryDirectory() as tmp:
            for a in audit.ARMS:
                np.savez(Path(tmp)/(a+'_closed.npz'), **surfaces)
            stats = audit.hold_window(Path(tmp), d, xyz, poses, U, V)
            self.assertEqual(stats['psm1']['deep_throughout'], [25])
            self.assertEqual(stats['psm1']['first_below_two'], 1)
            self.assertEqual(stats['psm1']['below_two_steps'], 1)
            self.assertEqual(stats['psm1']['first_below_two_phase'], 'review_7')
            self.assertEqual(stats['psm1']['longest_below_two_steps'], 1)
            self.assertAlmostEqual(stats['psm1']['min_deepest_mm'], 3.)
            self.assertEqual(stats['psm3']['min_deep'], 3)
            self.assertIsNone(stats['psm3']['first_below_two_phase'])
            rows[1]['contacts']['psm3'][1]['upper'] += .00001
            with self.assertRaisesRegex(ValueError, 'mesh disagrees'):
                audit.hold_window(Path(tmp), d, xyz, poses, U, V)


class Aim(unittest.TestCase):
    def test_stationary_and_small_shifts_do_not_change_commands(self):
        for shift in (0., .000008):
            target, log = policy.endpoint(U, U, U+W*shift, V, 2.)
            self.assertFalse(log['refreshed'])
            np.testing.assert_array_equal(target, U)

    def test_trigger_uses_forecast_but_command_uses_measurement(self):
        p = np.zeros(3)
        after = -.000010*V
        target, log = policy.endpoint(p, p, after, V, 2.)
        self.assertTrue(log['refreshed'])
        self.assertAlmostEqual(log['forecast_mm'], .06)
        np.testing.assert_allclose(target, after, atol=1e-11)

    def test_lateral_shift_cannot_extend_stroke_or_use_future_information(self):
        p = np.zeros(3)
        after = .000030*W
        target, rec = policy.endpoint(p, p, after, V, 2.)
        self.assertTrue(rec['refreshed'])
        self.assertGreater(target@W, 0.)
        self.assertAlmostEqual(np.linalg.norm(target+.002*V), .002)
        actual = .000066*W
        residual = float(np.linalg.norm(actual-target)*1000)
        rec.update(original_drift_mm=.066, residual_mm=residual, tip_error_mm=residual, tip_m=target.tolist())
        audit.check_endpoint([p, p, after, actual], V, 2., rec)
        for change in (dict(target_m=actual.tolist()), dict(refreshed=False), dict(forecast_mm=.1),
                       dict(tip_m=p.tolist(), tip_error_mm=.066), dict(original_drift_mm=.01)):
            with self.assertRaises(ValueError):
                audit.check_endpoint([p, p, after, actual], V, 2., dict(rec, **change))

    def test_unsafe_input_and_stale_opening_stop(self):
        p = np.zeros(3)
        for delta in (.000050*W, .00008*W, np.full(3, np.nan)):
            with self.assertRaises(ValueError):
                policy.endpoint(p, p, delta, V, 2.)
        for axis, limit in ((V, 0.), (V*2, 3.), (V, np.inf)):
            with self.assertRaises(ValueError):
                policy.endpoint(p, p, p, axis, limit)

    def test_actual_error_threshold_is_exclusive(self):
        p = np.zeros(3)
        target, rec = policy.endpoint(p, p, p, V, 2.)
        rec.update(original_drift_mm=.05, residual_mm=.05, tip_error_mm=.05, tip_m=target.tolist())
        with self.assertRaisesRegex(ValueError, 'unverified closure'):
            audit.check_endpoint([p, p, p, .00005*V], V, 2., rec)


def paired_rows():
    cases = run.base.load(run.PARENT)['cases']
    for row in cases:
        hit = bool(row['challenge'] and row['challenge']['detected'])
        row.update(previous_gate=row.get('failed_gate'), previous_completed=row['completed'],
                   previous_released=row['released'], completed=hit or not row['challenge'],
                   physical_recovery=dict(retained=3), recovery=dict(retained=3) if hit else None,
                   signal_hit=bool(row['challenge']), released=True, replicated=True, multi_pass=True,
                   frozen_target_ok=True, legacy_pass=hit or not row['challenge'], signals=[],
                   deep_checks=[dict(ids=[171, 195])]*3, changed_entry=False, refreshed=False,
                   hold={arm:dict(min_deep=2) for arm in audit.ARMS})
    return cases


class Tallies(unittest.TestCase):
    def test_distinguish_motion_from_legacy_and_signal_scores(self):
        rows = paired_rows()
        last = next(r for r in rows if not r['control'] and r['completed'])
        last.update(frozen_target_ok=False, legacy_pass=False, refreshed=True)
        last['hold']['psm3']['min_deep'] = 1
        result = audit.summarize(rows)
        self.assertTrue(result['comparison']['full_target_met'])
        c = result['counts']
        self.assertEqual(c['legacy_pass']['successes'], 11)
        self.assertEqual(c['multi_pass'], audit.grid.fraction(16, 16))
        self.assertEqual(c['posthoc_both_two_deep_every_frame']['successes'], 15)
        self.assertEqual(c['primary_labels_with_updated_aim']['completed']['successes'], 12)

    def test_control_drift_and_unrepaired_depth_stop_block_targets(self):
        for field in ('replicated', 'deep_checks'):
            rows = paired_rows()
            if field == 'replicated':
                next(r for r in rows if r['control'])[field] = False
            else:
                next(r for r in rows if r['previous_gate'] == 'reload')[field] = [dict(ids=[1])]*3
            result = audit.summarize(rows)
            self.assertFalse(result['comparison']['primary_target_met'])
            self.assertFalse(result['comparison']['full_target_met'])

    def test_cannot_promote_a_weak_label_or_omit_a_refusal(self):
        rows = paired_rows()
        weak = next(r for r in rows if not r['completed'])
        weak['recovery'] = weak['physical_recovery']
        with self.assertRaisesRegex(ValueError, 'strict recovery'):
            audit.summarize(rows)
        with self.assertRaisesRegex(ValueError, 'denominators'):
            audit.summarize(rows[:-1])
        weak.update(recovery=None, released=False)
        with self.assertRaisesRegex(ValueError, 'multi-signal'):
            audit.summarize(rows)


if __name__ == '__main__':
    unittest.main()
