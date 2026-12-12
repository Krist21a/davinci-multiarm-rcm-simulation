"""Offline mechanics for two registered iterations of the adaptive setup."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis')]
import bilateral_adaptive_policy as policy
import run_bilateral_adaptive_v1 as first
import run_bilateral_adaptive_v2 as second
import verify_bilateral_adaptive_v1 as audit

CFG = second.manifest()['adaptation']


class BoundedPolicy(unittest.TestCase):
    def test_thinner_layer_reduces_opening_only(self):
        for q in (.011, .009):
            self.assertEqual(policy.thickness_angle(CFG, q, .0006), q)
            self.assertEqual(policy.thickness_angle(CFG, q, .0007), q)
        self.assertEqual(policy.thickness_angle(CFG, .011, .0005), .006)
        self.assertEqual(policy.thickness_angle(CFG, .009, .0005), .004)
        self.assertEqual(policy.thickness_angle(CFG, .009, .0002), .004)

    def test_gate_equality_and_missing_side(self):
        self.assertIsNone(policy.deficient(dict(psm1=2.5, psm3=3.1), 2.5))
        self.assertEqual(policy.deficient(dict(psm1=1.85, psm3=3.1), 2.5), 'psm1')
        for observed in [dict(psm3=3.1), dict(psm1=2., psm3=2.), dict(psm1=np.nan, psm3=3.)]:
            with self.assertRaises(ValueError):
                policy.deficient(observed, 2.5)

    def test_invalid_measurements_stop(self):
        for value in (float('nan'), 0., -1., np.inf):
            with self.assertRaises(ValueError):
                policy.thickness_angle(CFG, .011, value)
            with self.assertRaises(ValueError):
                policy.correction(CFG, 'probe', value)

    def test_retries_and_bounds(self):
        self.assertEqual(policy.correction(CFG, 'depth', 2.5), 3.2)
        self.assertEqual(policy.correction(CFG, 'depth', 3.2), 3.6)
        self.assertEqual(policy.correction(CFG, 'probe', .009), .004)
        for args in [('depth', 3.6), ('probe', .004), ('depth', 2.5, 1), ('probe', .011, 1)]:
            with self.assertRaises(ValueError):
                policy.correction(CFG, *args)

    def test_material_transport_is_signed_and_uses_the_retained_nodes(self):
        start = np.zeros((14, 24, 3))
        end = start.copy()
        end[0, :4, 0] = [-.00005, -.00005, -.00003, .01]
        axis = np.array([1., 0., 0.])
        self.assertAlmostEqual(policy.transport(start, end, [0, 1, 2], axis), .05)
        self.assertAlmostEqual(policy.transport(start, end, [0, 1, 2], -axis), -.05)
        for ids in ([0, 1], [0, 0, 1], [0, 1, 312]):
            with self.assertRaises(ValueError):
                policy.transport(start, end, ids, axis)

    def test_opposite_side_margin_does_not_lower_the_gate(self):
        self.assertEqual(second.supporting_angle(CFG, .011, .04164), .007)
        self.assertEqual(second.supporting_angle(CFG, .011, .045), .011)
        self.assertEqual(second.supporting_angle(CFG, .011, .049), .011)
        self.assertEqual(second.supporting_angle(CFG, .006, .04164), .004)
        self.assertEqual(policy.deficient(dict(psm1=.04164, psm3=.03586), .04), 'psm3')
        self.assertEqual(policy.deficient(dict(psm1=.03719, psm3=.05000), .04), 'psm1')

    def test_versioned_grid_and_one_retry_are_unchanged(self):
        older = first.manifest()
        later = second.manifest()
        self.assertEqual(later['previous'], older['previous'])
        self.assertEqual(len(later['previous']['screen']['cases']), 12)
        change = later['adaptation'].pop('coordination')
        self.assertEqual(change['margin_fraction'], .90)
        self.assertEqual(later['adaptation'], older['adaptation'])
        self.assertEqual(older['adaptation']['probe_retries'], 1)


class InterlocksAndReplay(unittest.TestCase):
    def test_preload_through_cut_and_release(self):
        for driver in (first.adaptive, second):
            cls = 'CoordinatedTrial' if driver is second else 'AdaptiveTrial'
            w = Mock(u=np.array([1., 0., 0.]), sheet_origin=None)
            r = dict(scenario='nominal', events=[], decisions=[{}]*20)
            with unittest.mock.patch.object(driver, cls) as constructor:
                trial = constructor.return_value
                trial.extra, trial.raw, trial.frames = [], [], []
                trial.policy = dict(scenarios=dict(nominal=None))
                trial.target.side_effect = lambda side, mm: np.array([1. if side == 'psm1' else -1., 0., 0.])
                driver.run_trial(w, {}, r)
                self.assertEqual(r['origins'], {'psm1': [1., 0., 0.], 'psm3': [-1., 0., 0.]})
                self.assertEqual([c[0] for c in trial.method_calls], ['load', 'target', 'target', 'cut', 'release'])
                w.hold.assert_called_once()

    def test_port_reuse_requires_verified_cleanup(self):
        args = Mock(after_first=Path('test'), challenge='nominal')
        jobs = [(args, None, None, None)]
        for port, exited, free in [(24781, True, True), (24780, False, True), (24780, True, False)]:
            evidence = dict(outcome='completed', dedicated=dict(ports=[port, port+20], exited=exited,
                                                               ports_free=free))
            with unittest.mock.patch.object(second.base, 'load', return_value=evidence):
                with self.assertRaisesRegex(ValueError, 'unverified prior lane'):
                    second.wait_for_predecessors(24780, jobs)

    def test_paired_worker_can_follow_a_controlled_refusal(self):
        args = Mock(after_first=Path('test'), challenge='friction_040')
        evidence = dict(outcome='rejected', dedicated=dict(ports=[24783, 24803], exited=True, ports_free=True))
        with unittest.mock.patch.object(second.base, 'load', return_value=evidence):
            second.wait_for_predecessors(24783, [(args, None, None, None)])

    def make_trial(self):
        t = object.__new__(second.CoordinatedTrial)
        t.r = dict(scenario='offline')
        t.w = Mock()
        t.w.on_step = t.record_transition
        t.adjust_stage = 'open'
        t.adapt, t.extra = CFG, [0]*4
        t.grip = dict(open_rad=.075, arms=dict(psm1=dict(close_rad=.011), psm3=dict(close_rad=.009)))
        t.log = dict(actions=[dict(kind='probe')], probes=[dict(deficient='psm3', moved_mm=dict(psm1=.04164))])
        t.interlock = Mock()
        return t

    def test_tightening_precedes_release_and_cannot_repeat(self):
        t = self.make_trial()
        with unittest.mock.patch.object(first.adaptive.AdaptiveTrial, 'aperture_one') as send:
            t.aperture_one('psm3', .075)
            t.interlock.assert_called_once()
            self.assertEqual(send.call_args_list, [unittest.mock.call('psm1', .007), unittest.mock.call('psm3', .075)])
            with self.assertRaisesRegex(ValueError, 'unexpected retry'):
                t.aperture_one('psm3', .075)

    def test_no_margin_command_during_cut_or_depth_entry(self):
        for stage in ('cut', 'depth'):
            t = self.make_trial()
            if stage == 'cut':
                t.w.on_step = t.pause_tick
            else:
                t.log['actions'][0]['kind'] = 'depth'
            with unittest.mock.patch.object(first.adaptive.AdaptiveTrial, 'aperture_one') as send:
                t.aperture_one('psm3', .075)
                send.assert_called_once_with('psm3', .075)
                t.interlock.assert_not_called()

    def test_refused_support_command_never_opens_the_other_side(self):
        t = self.make_trial()
        with unittest.mock.patch.object(first.adaptive.AdaptiveTrial, 'aperture_one',
                                       side_effect=ValueError('refused')) as send:
            with self.assertRaises(ValueError):
                t.aperture_one('psm3', .075)
            send.assert_called_once_with('psm1', .007)
            self.assertEqual(t.grip['arms']['psm1']['close_rad'], .011)

    def test_replay_rejects_outward_motion_or_wrong_angle(self):
        coords = np.vstack((np.eye(3), np.zeros(3)))
        def pair(theta):
            c, s = np.cos(theta), np.sin(theta)
            return [coords@np.array([[1., 0., 0.], [0., c, -d*s], [0., d*s, c]]) for d in (-1, 1)]
        audit.verify_angle(pair(0.), pair(.004), .004)
        with self.assertRaises(ValueError):
            audit.verify_angle(pair(0.), pair(-.004), .004)
        with self.assertRaises(ValueError):
            audit.verify_angle(pair(0.), pair(.005), .004)

    def test_unchanged_completion_counts_are_not_sufficient(self):
        rows = [dict(previous_completed=i < 9, replicated=i < 9, completed=True) for i in range(12)]
        self.assertTrue(audit.compare(rows)['target_met'])
        rows[1]['replicated'] = False
        self.assertFalse(audit.compare(rows)['target_met'])
        rows[1]['replicated'] = True
        rows[-1]['completed'] = False
        self.assertFalse(audit.compare(rows)['target_met'])


if __name__ == '__main__':
    unittest.main()
