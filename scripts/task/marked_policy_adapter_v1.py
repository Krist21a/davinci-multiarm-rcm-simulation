"""Trusted adapter from frozen marked optical proposals to policy decisions."""
from collections import Counter
from types import FunctionType, SimpleNamespace

import m7_marked_hinge_v1 as frozen
from marked_policy_v1 import Action, CoordinationPolicy, Cue


class PolicyAdapter:
    def __init__(self, policy: CoordinationPolicy):
        self.policy = policy
        self.calls = Counter()
        self.port_bindings = 0

    def request(self, cue):
        if not isinstance(cue, Cue):
            raise ValueError('unrecognized optical cue')
        self.calls[cue.value] += 1
        action = self.policy.decide(cue)
        if not isinstance(action, Action):
            raise ValueError('unrecognized policy action')
        return action is Action.REQUEST_GUARDED

    def _steering(self, m6):
        def preference(*args):
            pref = m6.feedback.view_error(*args)
            if pref is not None and pref[0] == 'tracking' and not self.request(Cue.TRACKING):
                return None
            return pref

        bounded = frozen.variant(
            m6.view_v2.steer,
            v1=SimpleNamespace(pixel_jacobian=m6.feedback.pixel_jacobian, view_error=preference))

        def steer(*args):
            req, offsets = bounded(*args)
            if req is not None and req[0] != 'tracking':
                if req[0] not in ('parallax', 'edge'):
                    raise ValueError('unrecognized view request')
                if not self.request(Cue.REQUIRED_VIEW):
                    raise ValueError('fixed camera: required ' + req[0])
            return req, offsets

        return steer

    def port(self, arm, block):
        if arm != 'fixed':
            raise ValueError('unregistered policy arm')
        m6 = frozen.m6
        steer = self._steering(m6)
        fn = m6.Port.capture
        capture_fn = FunctionType(fn.__code__, dict(fn.__globals__, view_v2=SimpleNamespace(steer=steer)),
                                  fn.__name__, fn.__defaults__, fn.__closure__)
        adapter = self

        class GuardedPort(m6.Port):
            capture = capture_fn

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                adapter.port_bindings += 1
                self.stress = frozen.Challenge(block['case'], block['factor'])

            def recover(self, state):
                if state != 'RECOVER_TENSION':
                    raise ValueError('unsupported recovery')
                if not adapter.request(Cue.SUPPORT_DEFICIT):
                    raise ValueError('fixed traction: optical recovery required')
                return super().recover(state)

        return GuardedPort
