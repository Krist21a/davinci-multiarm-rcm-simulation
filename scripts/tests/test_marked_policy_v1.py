"""Unit tests for the trusted marked optical policy seam."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS / 'task'))
sys.path.insert(0, str(SCRIPTS / 'vision'))

from marked_policy_v1 import Action, Cue, FixedPolicy
import marked_policy_adapter_v1 as adapter_module
from marked_policy_adapter_v1 import PolicyAdapter


observed_requests = []


def steer_probe(*args):
    """Minimal steering body whose v1 binding is replaced by the adapter."""
    request = v1.view_error(*args)  # noqa: F821 - supplied in rebound globals
    observed_requests.append(request)
    return request, 'offsets'


class SpyPolicy:
    def __init__(self, action):
        self.action = action
        self.seen = []

    def decide(self, cue):
        self.seen.append(cue)
        return self.action


class InvalidPolicy:
    def __init__(self, result):
        self.result = result
        self.seen = []

    def decide(self, cue):
        self.seen.append(cue)
        return self.result


class FixedPolicyTests(unittest.TestCase):
    def test_fixed_policy_holds_every_registered_cue_and_rejects_unknown(self):
        policy = FixedPolicy()
        for cue in Cue:
            self.assertIs(policy.decide(cue), Action.HOLD)
        for unknown in ('tracking', None, True, object()):
            with self.subTest(unknown=unknown), self.assertRaises(ValueError):
                policy.decide(unknown)

    def test_adapter_rejects_non_cue_with_enum_like_value_before_dispatch(self):
        policy = SpyPolicy(Action.REQUEST_GUARDED)
        adapter = PolicyAdapter(policy)
        impostor = SimpleNamespace(value='tracking', truth=123)
        with self.assertRaisesRegex(ValueError, 'unrecognized optical cue'):
            adapter.request(impostor)
        self.assertEqual(policy.seen, [])
        self.assertEqual(dict(adapter.calls), {})

    def test_adapter_rejects_non_enum_actions_without_forwarding_them(self):
        for result in ('request_guarded', True, None):
            policy = InvalidPolicy(result)
            adapter = PolicyAdapter(policy)
            with self.subTest(result=result), self.assertRaises(ValueError):
                adapter.request(Cue.TRACKING)
            self.assertEqual(policy.seen, [Cue.TRACKING])
            self.assertEqual(adapter.calls['tracking'], 1)

    def test_adapter_returns_boolean_guard_decision_and_counts_by_cue_value(self):
        hold = PolicyAdapter(SpyPolicy(Action.HOLD))
        guarded = PolicyAdapter(SpyPolicy(Action.REQUEST_GUARDED))
        self.assertFalse(hold.request(Cue.TRACKING))
        self.assertTrue(guarded.request(Cue.REQUIRED_VIEW))
        self.assertEqual(dict(hold.calls), {'tracking': 1})
        self.assertEqual(dict(guarded.calls), {'required_view': 1})


class SteeringTests(unittest.TestCase):
    def fixture(self, optical_result, action):
        policy = SpyPolicy(action)
        adapter = PolicyAdapter(policy)
        feedback = SimpleNamespace(
            view_error=mock.Mock(return_value=optical_result),
            pixel_jacobian=object())
        m6 = SimpleNamespace(feedback=feedback, view_v2=SimpleNamespace(steer=steer_probe))
        observed_requests.clear()
        return adapter._steering(m6), policy, feedback

    def test_tracking_is_suppressed_before_bounded_solver_when_policy_holds(self):
        tracking = ('tracking', 2.0, object(), None)
        steer, policy, feedback = self.fixture(tracking, Action.HOLD)
        self.assertEqual(steer('frame', 'observation'), (None, 'offsets'))
        self.assertEqual(observed_requests, [None])
        self.assertEqual(policy.seen, [Cue.TRACKING])
        feedback.view_error.assert_called_once_with('frame', 'observation')

    def test_tracking_is_forwarded_when_policy_requests_guarded_action(self):
        tracking = ('tracking', 2.0, object(), None)
        steer, policy, _ = self.fixture(tracking, Action.REQUEST_GUARDED)
        self.assertEqual(steer('frame'), (tracking, 'offsets'))
        self.assertEqual(observed_requests, [tracking])
        self.assertEqual(policy.seen, [Cue.TRACKING])

    def test_required_edge_and_parallax_refuse_for_fixed_hold(self):
        for mode in ('edge', 'parallax'):
            request = (mode, 3.0, object(), None)
            steer, policy, _ = self.fixture(request, Action.HOLD)
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, 'fixed camera: required ' + mode):
                steer('frame')
            self.assertEqual(observed_requests, [request])
            self.assertEqual(policy.seen, [Cue.REQUIRED_VIEW])

    def test_required_edge_is_forwarded_when_policy_requests_guarded_action(self):
        request = ('edge', 3.0, object(), None)
        steer, policy, _ = self.fixture(request, Action.REQUEST_GUARDED)
        self.assertEqual(steer('frame'), (request, 'offsets'))
        self.assertEqual(policy.seen, [Cue.REQUIRED_VIEW])

    def test_unrecognized_view_request_is_rejected_before_policy_dispatch(self):
        steer, policy, _ = self.fixture(('unknown', 1.0, object(), None), Action.REQUEST_GUARDED)
        with self.assertRaisesRegex(ValueError, 'unrecognized view request'):
            steer('frame')
        self.assertEqual(policy.seen, [])

    def test_no_optical_request_stays_none_without_policy_dispatch(self):
        steer, policy, _ = self.fixture(None, Action.REQUEST_GUARDED)
        self.assertEqual(steer('frame'), (None, 'offsets'))
        self.assertEqual(observed_requests, [None])
        self.assertEqual(policy.seen, [])


class GuardedPortTests(unittest.TestCase):
    def fixture(self, action):
        policy = SpyPolicy(action)
        adapter = PolicyAdapter(policy)
        block = {'case': 'relax_large', 'factor': 0.9, 'seed': 73100541}
        port_class = adapter.port('fixed', block)
        return adapter, policy, port_class

    def test_hold_refuses_recovery_before_parent_and_policy_received_only_enum(self):
        adapter, policy, port_class = self.fixture(Action.HOLD)
        instance = object.__new__(port_class)
        with mock.patch.object(adapter_module.frozen.m6.Port, 'recover') as parent:
            with self.assertRaisesRegex(ValueError, 'fixed traction'):
                instance.recover('RECOVER_TENSION')
        parent.assert_not_called()
        self.assertEqual(policy.seen, [Cue.SUPPORT_DEFICIT])
        self.assertTrue(all(type(cue) is Cue for cue in policy.seen))
        self.assertEqual(dict(adapter.calls), {'support_deficit': 1})

    def test_guarded_recovery_goes_exactly_through_parent_recover(self):
        _, policy, port_class = self.fixture(Action.REQUEST_GUARDED)
        instance = object.__new__(port_class)
        sentinel = object()
        calls = []

        def parent_recover(self, state):
            calls.append((self, state))
            return sentinel

        with mock.patch.object(adapter_module.frozen.m6.Port, 'recover', parent_recover):
            self.assertIs(instance.recover('RECOVER_TENSION'), sentinel)
        self.assertEqual(calls, [(instance, 'RECOVER_TENSION')])
        self.assertEqual(policy.seen, [Cue.SUPPORT_DEFICIT])

    def test_unknown_recovery_state_is_rejected_without_policy_or_parent(self):
        _, policy, port_class = self.fixture(Action.REQUEST_GUARDED)
        instance = object.__new__(port_class)
        with mock.patch.object(adapter_module.frozen.m6.Port, 'recover') as parent:
            with self.assertRaisesRegex(ValueError, 'unsupported recovery'):
                instance.recover('READ')
        parent.assert_not_called()
        self.assertEqual(policy.seen, [])

    def test_unknown_arm_is_refused_without_policy_dispatch(self):
        policy = SpyPolicy(Action.REQUEST_GUARDED)
        adapter = PolicyAdapter(policy)
        with self.assertRaisesRegex(ValueError, 'unregistered policy arm'):
            adapter.port('view', {'case': 'nominal', 'factor': 1.0})
        self.assertEqual(policy.seen, [])

    def test_port_init_counts_binding_and_creates_challenge_without_policy_dispatch(self):
        adapter, policy, port_class = self.fixture(Action.REQUEST_GUARDED)

        def parent_init(self, *args, **kwargs):
            self.parent_init = (args, kwargs)

        with mock.patch.object(adapter_module.frozen.m6.Port, '__init__', parent_init):
            instance = port_class('world', 'report', plan={'traction': None, 'camera': None})
        self.assertEqual(adapter.port_bindings, 1)
        self.assertIsInstance(instance.stress, adapter_module.frozen.Challenge)
        self.assertEqual(instance.stress.case, 'relax_large')
        self.assertEqual(instance.stress.factor, 0.9)
        self.assertEqual(policy.seen, [])


if __name__ == '__main__':
    unittest.main()
