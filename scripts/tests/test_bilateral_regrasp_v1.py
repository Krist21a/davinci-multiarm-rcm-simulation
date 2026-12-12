"""Offline mechanics and state-machine checks for Phase 2.4."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis')]
import bilateral_grip_monitor as monitor
import run_bilateral_regrasp_v1 as live


class GripMonitorTests(unittest.TestCase):
    def setUp(self):
        self.nodes = np.zeros((14, 24, 3))
        self.nodes[:, :, 0] = np.arange(24)*.001
        self.nodes[:, :, 2] = np.arange(14)[:, None]*.001
        self.tcp = np.eye(3, 4)
        self.ids = [26, 27, 28, 29, 30, 31, 32]
        self.saved = monitor.reference(self.contacts(self.ids))

    def contacts(self, ids):
        return [dict(node=i, local_xyz=((self.nodes.reshape(-1, 3)[i]-self.tcp[:, 3])
                                      @self.tcp[:, :3]).tolist(), lower=-.0002, upper=.0002) for i in ids]

    def measure(self, ids=None, contacts=None):
        items = self.contacts(self.ids if ids is None else ids) if contacts is None else contacts
        return monitor.measure(self.nodes, self.tcp, items, self.saved, set(self.saved),
                               self.tcp[:, 0], self.tcp[:, 2], 0, .0006, 3, 2.5, .15)

    def test_common_rigid_motion_is_not_slip(self):
        self.tcp[:, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
        self.tcp[:, 3] = [.001, .02, -.031]
        self.nodes = self.nodes@self.tcp[:, :3].T+self.tcp[:, 3]
        self.assertEqual(self.measure()['state'], 'stable')

    def test_tangential_slip_and_loss_are_distinct(self):
        self.tcp[2, 3] = .0002
        state = self.measure()
        self.assertEqual(state['state'], 'slip')
        self.assertAlmostEqual(state['drift_mm'], .2)
        self.assertEqual(self.measure([])['state'], 'lost')

    def test_departed_points_remain_in_reference(self):
        self.nodes.reshape(-1, 3)[self.ids[3:], 2] += .0003
        self.assertEqual(self.measure(self.ids[:3])['state'], 'slip')

    def test_no_credit_for_replacement_or_shallow_points(self):
        self.assertEqual(self.measure([27, 28, 33, 34])['state'], 'weak')
        self.nodes[:, :, 0] *= .2
        self.assertEqual(self.measure()['state'], 'weak')

    def test_reject_inconsistent_or_wrong_side_or_invalid_coordinates(self):
        for change in [dict(upper=-.0001), dict(lower=-.0004), dict(local_xyz=[.01, 0., 0.]),
                       dict(node=27), dict(node=312)]:
            contacts = self.contacts(self.ids)
            contacts[0].update(change)
            with self.assertRaises(ValueError):
                self.measure(contacts=contacts)
        self.tcp[2, 3] = np.nan
        with self.assertRaises(ValueError):
            self.measure()

    def test_only_one_recoverable_side_at_entrance(self):
        for a, b in [('psm1', 'psm3'), ('psm3', 'psm1')]:
            state = {a: dict(state='stable'), b: dict(state='stable')}
            self.assertIsNone(monitor.intervention(state, False, False))
            state[a]['state'] = 'lost'
            self.assertEqual(monitor.intervention(state, True, True), a)
            for parked, available in [(True, False), (False, True)]:
                with self.assertRaises(ValueError):
                    monitor.intervention(state, parked, available)
            state[b]['state'] = 'slip'
            with self.assertRaises(ValueError):
                monitor.intervention(state, True, True)

    def test_pause_blocks_all_cutter_commands(self):
        trial = object.__new__(live.RegraspTrial)
        trial.paused = True
        trial.port = Mock()
        for method, arg in [(trial.move, np.zeros(6)), (trial.scissors, True), (trial.scissors, False)]:
            with self.assertRaisesRegex(ValueError, 'locked'):
                method(arg)
        self.assertFalse(trial.port.mock_calls)

    def test_unparked_loss_stops_before_feedback_or_recovery(self):
        trial = object.__new__(live.RegraspTrial)
        trial.r = dict(phase='advance_7', events=[])
        trial.port = Mock()
        trial.policy = dict(attempts=1)
        trial.observe = Mock(return_value=dict(health={'psm1': dict(state='lost'), 'psm3': dict(state='stable')}))
        with patch.object(trial, 'recover') as action, patch.object(live.tension.TensionTrial, 'track') as parent:
            with self.assertRaisesRegex(ValueError, 'hold'):
                trial.track()
            action.assert_not_called()
            parent.assert_not_called()
        self.assertTrue(trial.paused)

    def test_injector_does_not_lock_or_choose_the_recovery_arm(self):
        trial = object.__new__(live.RegraspTrial)
        trial.paused = False
        trial.w = Mock()
        trial.r = dict(events=[])
        trial.aperture_one = Mock()
        with self.assertRaisesRegex(ValueError, 'unobserved'):
            trial.inject(dict(arm='psm3', open_rad=.075))
        trial.aperture_one.assert_called_once_with('psm3', .075)
        trial.w.steps.assert_called_once_with(1)
        self.assertFalse(trial.paused)

    def test_measured_pose_and_budget_precede_recovery(self):
        for closed, position, attempts, recover in [(True, 0., 0, True), (False, 0., 0, False),
                                                     (True, .01, 0, False), (True, 0., 1, False)]:
            trial = object.__new__(live.RegraspTrial)
            trial.r = dict(phase='review_5', events=[{}]*attempts)
            trial.policy = dict(attempts=1)
            trial.port = Mock()
            trial.port.closed.return_value = closed
            trial.port.q.return_value = np.full(6, position)
            trial.entry = np.zeros(6)
            trial.tick = 30
            trial.observe = Mock(return_value=dict(health={'psm1': dict(state='stable'), 'psm3': dict(state='lost')}))
            trial.start_pause = Mock()
            trial.recover = Mock()
            if recover:
                trial.track()
                trial.start_pause.assert_called_once()
                trial.recover.assert_called_once_with('psm3')
            else:
                with self.assertRaises(monitor.GripHold):
                    trial.track()
                trial.start_pause.assert_not_called()
                trial.recover.assert_not_called()


if __name__ == '__main__':
    unittest.main()
