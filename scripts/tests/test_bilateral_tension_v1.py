"""Control and audit tests for Phase 2.3. No simulator required."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis')]
import run_bilateral_tension_v1 as live
import verify_bilateral_tension_v1 as audit
from bilateral_tension_policy import decision

SPEC = json.loads((ROOT/'config/task/bilateral_tension_v1.json').read_bytes())


class FeedbackTests(unittest.TestCase):
    def test_preload_command_is_a_ramp_to_the_setpoint(self):
        values = [audit.commanded_pull(dict(phase='preload', tick=k, pull_mm=.20)) for k in range(1, 11)]
        np.testing.assert_allclose(values, np.repeat([.05, .10, .15, .20, .20], 2))
        self.assertEqual(audit.commanded_pull(dict(phase='review_5', tick=3, pull_mm=.15)), .15)

    def test_reject_asymmetric_correction(self):
        u = np.array([1., 0., 0.])
        origins = {a: np.zeros(3) for a in audit.ARMS}
        item = dict(before_mm=.2, after_mm=.175, delta_mm=-.025, accepted=list(audit.ARMS),
                    commands={a: np.zeros(6) for a in audit.ARMS},
                    tcp_before={a: -sign*u*.0002 for a, sign in audit.ARMS.items()},
                    tcp_after={a: -sign*u*.000175 for a, sign in audit.ARMS.items()})
        audit.check_motion(item, origins, u)
        item['tcp_after']['psm3'] = item['tcp_before']['psm3']
        with self.assertRaises(ValueError):
            audit.check_motion(item, origins, u)

    def test_feedback_sign_and_deadband(self):
        for strain, expected in [(.11, 0.), (.109, 0.), (.111, 0.), (.113, -.018), (.107, .018)]:
            self.assertAlmostEqual(decision(SPEC, 'feedback', .1, strain)['delta_mm'], expected)

    def test_no_extra_pull_or_inward_push(self):
        for pull in np.linspace(0, .2, 21):
            for strain in np.linspace(.02, .25, 24):
                item = decision(SPEC, 'feedback', pull, strain)
                self.assertLessEqual(abs(item['delta_mm']), .025000001)
                self.assertTrue(0. <= item['after_mm'] <= .2)
                self.assertGreaterEqual(item['delta_mm']*item['error'], 0)
        self.assertTrue(decision(SPEC, 'feedback', 0., .16)['saturated'])
        self.assertTrue(decision(SPEC, 'feedback', .2, .05)['saturated'])

    def test_fixed_observes_without_actuation(self):
        d = decision(SPEC, 'fixed', .2, .19)
        self.assertTrue(d['rate_limited'])
        self.assertLess(d['proposed_mm'], .2)
        self.assertEqual(d['delta_mm'], 0)

    def test_reject_invalid_inputs(self):
        for pull, strain in [(0, np.nan), (.1, np.inf), (np.nan, .11), (-.01, .11),
                             (.201, .1), (.1, .251), (.1, .019)]:
            with self.assertRaises(ValueError):
                decision(SPEC, 'feedback', pull, strain)
        with self.assertRaises(ValueError):
            decision(SPEC, 'unregistered', .1, .11)

    def test_moving_window_and_same_bond_are_distinct(self):
        # No change in material extension, but a different observation window.
        centre = np.zeros((442, 14, 2, 3))
        centre[:, :, 1, 0] = 1+np.arange(14)*.01
        closures = np.zeros(442, dtype=int)
        closures[-1] = 4
        signal, fixed = audit.recompute(centre, np.ones(14), closures, 9)
        np.testing.assert_allclose(signal[[0, -1]], [.07, .115])
        np.testing.assert_allclose(fixed, .09)
        centre[0, 0, 1, 2] = np.nan
        with self.assertRaises(ValueError):
            audit.recompute(centre, np.ones(14), closures, 9)

    def test_missing_feedback_or_worse_fixed_bond_cannot_pass(self):
        fixed = dict(settled_mae=.02, post_cut_mae=.02, ready_fixed_strain=.16, paired_moves=0)
        good = dict(settled_mae=.01, post_cut_mae=.015, ready_fixed_strain=.13, paired_moves=5)
        self.assertTrue(audit.compare(fixed, good, SPEC)['passed'])
        for change in [dict(paired_moves=0), dict(settled_mae=.017), dict(post_cut_mae=.02),
                       dict(ready_fixed_strain=.161)]:
            self.assertFalse(audit.compare(fixed, dict(good, **change), SPEC)['passed'])

    def trial(self):
        t = live.TensionTrial.__new__(live.TensionTrial)
        t.port = Mock(closures=1)
        t.port.q.return_value = t.entry = np.zeros(6)
        t.port.closed.return_value = True
        t.r = dict(phase='review_3', mode='feedback', decisions=[], tracking=[])
        t.cfg, t.tick, t.pull = SPEC, 16, .2
        t.spec = dict(targets=[3, 5, 7, 9])
        t.axis = dict.fromkeys(audit.ARMS, np.array([0, 0, 1]))
        t.normal = np.array([0, 1, 0])
        t.w, t.positions, t.target = Mock(), Mock(), Mock()
        return t

    def test_no_motion_with_open_or_displaced_cutter(self):
        t = self.trial()
        t.port.closed.return_value = False
        with self.assertRaisesRegex(ValueError, 'closed cutter'):
            t.update(dict(strain=.15))
        t.port.closed.return_value = True
        t.port.q.return_value = np.ones(6)
        with self.assertRaisesRegex(ValueError, 'closed cutter'):
            t.update(dict(strain=.15))
        t.w.tool_command.assert_not_called()

    def test_ik_preflight_on_both_sides(self):
        t = self.trial()
        with patch.object(live, 'joint_solution', side_effect=[np.zeros(6), ValueError('IK')]):
            with self.assertRaisesRegex(ValueError, 'IK'):
                t.update(dict(strain=.15))
        t.w.tool_command.assert_not_called()
        self.assertEqual(t.pull, .2)

    def test_partial_actuation_stops_without_stepping(self):
        t = self.trial()
        t.w._tool_q.return_value = (np.zeros(6), None)
        t.w.tool_command.side_effect = [True, False]
        with patch.object(live, 'joint_solution', return_value=np.zeros(6)):
            with self.assertRaisesRegex(ValueError, 'refused'):
                t.update(dict(strain=.15))
        self.assertEqual(t.r['decisions'][0]['accepted'], ['psm1'])
        self.assertTrue(all(c.kwargs['n'] == 0 for c in t.w.tool_command.call_args_list))
        t.w.steps.assert_not_called()
        self.assertEqual(t.pull, .2)


if __name__ == '__main__':
    unittest.main()
