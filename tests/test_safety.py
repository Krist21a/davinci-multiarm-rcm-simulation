"""Control isolation, fail-closed preflight and transaction fault injection."""

import unittest
from dataclasses import FrozenInstanceError, replace
from unittest.mock import Mock, patch

import numpy as np

from davinci_rcm.safety import (
    Action, GroundTruth, JawAction, SafetyDecision, TruthReadInControl, Veto, control_context,
)
from davinci_rcm.sim import FakeBackend, FakeSignals
from davinci_rcm.sim.fake import _FakeEngine

MOVE = Action("psm2", (1, -1, .021, .12, -.06, .01))


class TruthTests(unittest.TestCase):
    def setUp(self):
        self.source = Mock(return_value={
            "nodes": np.zeros((1, 3)), "constraints": [[1, 2, 0]],
            "grasped": {"psm1": 4, "psm3": 5}, "torn": 0, "cut_m": .006, "median_strain": .08,
        })
        self.truth = GroundTruth(self.source)

    def test_untagged_policy_and_nested_escalation_blocked_before_read(self):
        with self.assertRaises(TruthReadInControl):
            self.truth.read()
        for scope in (control_context(), self.truth.purpose("control"), self.truth.purpose("policy")):
            with scope:
                with self.assertRaises(TruthReadInControl):
                    self.truth.read()
                with self.assertRaises(TruthReadInControl), self.truth.purpose("scorer"):
                    self.truth.read()
                with self.assertRaises(TruthReadInControl), GroundTruth(self.source).purpose("scorer"):
                    self.fail("unexpected privilege escalation")
        with self.assertRaises(TruthReadInControl), self.truth.purpose("debug"):
            self.fail("unknown purpose admitted")
        self.source.assert_not_called()

    def test_read_only_scorer_and_scope_restoration(self):
        with self.truth.purpose("scorer"):
            record = self.truth.read()
            with self.assertRaises(TypeError):
                record["nodes"][0][1] = 9
            with self.assertRaises(TypeError):
                record["grasped"]["psm1"] = 0
            with control_context(), self.assertRaises(TruthReadInControl):
                self.truth.read()
            self.assertEqual(self.truth.read()["constraints"], ((1, 2, 0),))
        with self.assertRaises(TruthReadInControl):
            self.truth.read()

    def test_snapshot_shares_only_immutable_integer_tables(self):
        table = (1, 2, 0)
        nested = (1, [2, 0])
        truth = GroundTruth(lambda: dict(table=table, nested=nested))
        with truth.purpose("scorer"):
            snapshot = truth.read()
        nested[1][0] = 7
        self.assertIs(snapshot["table"], table)
        self.assertEqual(snapshot["nested"], (1, (2, 0)))
        with control_context(), self.assertRaises(TruthReadInControl):
            truth.read()

    def test_monitor_has_enum_only(self):
        kwargs = dict(minimum=3, maximum_m=.010, max_strain=.25, require_support=True)
        with self.assertRaises(TruthReadInControl):
            self.truth.monitor(**kwargs)
        with self.truth.purpose("safety_monitor"):
            with self.assertRaises(TruthReadInControl):
                self.truth.read()
            with self.assertRaises(TruthReadInControl), self.truth.purpose("scorer"):
                self.fail("monitor elevated")
            self.assertIs(self.truth.monitor(**kwargs), Veto.CLEAR)
            self.source.side_effect = RuntimeError("sensitive geometry")
            self.assertIs(self.truth.monitor(**kwargs), Veto.UNKNOWN)


class ShieldTests(unittest.TestCase):
    def test_impossible_commands_never_reach_actuator(self):
        commands = (None, True, {"allowed": True}, SafetyDecision(True, "forged", "ok"),
                    Action("psm4", MOVE.target), Action("ecm", MOVE.target),
                    Action("psm2", (0, 0, .08, 0, 0, 0)), Action("psm2", (1, 0, .01, 0, 9, 0)),
                    Action("ecm", (np.nan, 0, .08)), JawAction("psm3", 1.1), JawAction("ecm", 0),
                    JawAction("psm2", -1), JawAction("psm2", True))
        with FakeBackend() as backend, patch.object(_FakeEngine, "write") as write:
            for command in commands:
                with self.subTest(command=command):
                    self.assertFalse(backend.apply_action(command))
            write.assert_not_called()

    def test_preflight_rejections_and_no_raw_data_in_decisions(self):
        cases = [
            (dict(joints_ok=False), "joint_limit"),
            (dict(collision_free=False), "collision"),
            (dict(drift_m=(0, 0, 0, .000501)), "rcm_drift"),
            (dict(identified=("420172", "420006", "420093", "endoscope_camera")), "instrument_role"),
            (dict(contacts=(3, 2)), "weak_grasp"),
            (dict(contacts=(0, 4)), "weak_grasp"),
            (dict(torn=17), "tear"),
            (dict(cut_m=.010001), "overcut"),
            (dict(median_strain=.251), "strain"),
        ]
        for kwargs, code in cases:
            with self.subTest(code=code), FakeBackend(initial=FakeSignals(**kwargs)) as backend:
                before = backend.observe()
                decision = backend.apply_action(MOVE)
                self.assertFalse(decision.allowed)
                self.assertEqual(decision.code, code)
                self.assertFalse(decision.rolled_back)
                self.assertFalse(any(x.isdigit() for x in decision.reason))
                np.testing.assert_array_equal(backend.observe().joint_positions, before.joint_positions)
                with self.assertRaises(FrozenInstanceError):
                    decision.allowed = True

    def test_exact_inclusive_limits_and_control_dispatch(self):
        good = FakeSignals(contacts=(3, 3), drift_m=(.0005,) * 4, cut_m=.010, median_strain=.25)
        with FakeBackend(initial=good) as backend, control_context():
            self.assertTrue(backend.check_command(MOVE))
            self.assertTrue(backend.apply_action(MOVE))
            self.assertTrue(backend.step())

    def test_missing_malformed_or_exceptional_reads_fail_closed(self):
        for fields in (dict(drift_m=(0, 0, 0)), dict(drift_m=(0, 0, -1, 0)),
                       dict(drift_m=(0, 0, np.nan, 0)), dict(collision_free=1),
                       dict(joints_ok=None), dict(contacts=(None, 3)), dict(contacts=()),
                       dict(torn=False), dict(identified=None), dict(cut_m=np.inf),
                       dict(median_strain=None)):
            with self.subTest(fields=fields), FakeBackend(initial=FakeSignals(**fields)) as backend:
                self.assertEqual(backend.apply_action(MOVE).code, "missing_reading")
        for method in ("structure", "readings"):
            with FakeBackend() as backend, patch.object(_FakeEngine, method, side_effect=OSError("secret")):
                decision = backend.apply_action(MOVE)
                self.assertEqual(decision.code, "missing_reading")
                self.assertNotIn("secret", repr(decision))

    def test_grasp_acquisition_does_not_bypass_cutter_guard(self):
        with FakeBackend(initial=FakeSignals(contacts=(0, 0))) as backend:
            self.assertTrue(backend.apply_action(JawAction("psm1", .1)))
            self.assertEqual(backend.apply_action(JawAction("psm2", 0)).code, "weak_grasp")
            self.assertEqual(backend.apply_action(MOVE).code, "weak_grasp")

    def test_opening_grasper_invalidates_support(self):
        with FakeBackend() as backend:
            self.assertTrue(backend.apply_action(JawAction("psm1", .1)))
            self.assertEqual(backend.apply_action(MOVE).code, "weak_grasp")

    def test_post_write_exception_and_failed_commit_restore_the_checkpoint(self):
        for method in ("commit", "structure"):
            with self.subTest(method=method), FakeBackend() as backend:
                before = backend.observe()
                if method == "commit":
                    failure = patch.object(_FakeEngine, "commit", return_value=False)
                else:
                    sample = dict(torn=0, cut_m=.001, median_strain=.08, grasped={"psm1": 4, "psm3": 3})
                    failure = patch.object(_FakeEngine, "structure", side_effect=[sample, TimeoutError()])
                with failure:
                    decision = backend.apply_action(MOVE)
                self.assertFalse(decision)
                self.assertTrue(decision.rolled_back)
                np.testing.assert_array_equal(backend.observe().joint_positions, before.joint_positions)

    def test_collision_drift_lost_grip_and_damage_restore_all_encoders(self):
        for fields in (dict(collision_free=False), dict(drift_m=(.001,)*4), dict(torn=1),
                       dict(cut_m=.011), dict(contacts=(2, 3)), dict(median_strain=None)):
            with self.subTest(fields=fields), FakeBackend(after_write=FakeSignals(**fields)) as backend:
                before = backend.observe().joint_positions
                self.assertTrue(backend.check_command(MOVE))
                decision = backend.apply_action(MOVE)
                self.assertFalse(decision)
                self.assertTrue(decision.rolled_back)
                np.testing.assert_array_equal(before, backend.observe().joint_positions)
                self.assertTrue(backend.check_command(MOVE))

    def test_actuator_failure_and_failed_rollback_latch(self):
        with FakeBackend() as backend, patch.object(_FakeEngine, "write", side_effect=TimeoutError):
            self.assertTrue(backend.apply_action(MOVE).rolled_back)
            with patch.object(_FakeEngine, "rollback", return_value=False):
                rejected = backend.apply_action(MOVE)
                self.assertFalse(rejected.rolled_back)
                self.assertEqual(rejected.code, "rollback_failed")
            self.assertEqual(backend.apply_action(MOVE).code, "reset_required")
            self.assertFalse(backend.step())
            backend.reset()
            self.assertTrue(backend.check_command(MOVE))

    def test_preflight_never_authorizes_stale_or_replayed_write(self):
        with FakeBackend() as backend:
            approval = backend.check_command(MOVE)
            with patch.object(_FakeEngine, "readings", side_effect=TimeoutError):
                self.assertFalse(backend.apply_action(approval))
                self.assertFalse(backend.apply_action(MOVE))

    def test_separate_ticks_cannot_skip_grasp_check(self):
        def lose_contact(engine):
            engine.signals = replace(engine.signals, contacts=(1, 3))

        with FakeBackend() as backend:
            self.assertTrue(backend.apply_action(MOVE))
            self.assertTrue(backend.step())
            with patch.object(_FakeEngine, "tick", lose_contact):
                self.assertEqual(backend.step().code, "weak_grasp")

    def test_unsafe_tick_stops_batch_and_requires_reset(self):
        def lose_contact(engine):
            engine.ticks += 1
            if engine.ticks == 2:
                engine.signals = replace(engine.signals, contacts=(3, 0))

        with FakeBackend() as backend, patch.object(_FakeEngine, "tick", lose_contact):
            self.assertTrue(backend.apply_action(MOVE))
            self.assertEqual(backend.step(3).code, "weak_grasp")
            self.assertEqual(backend.observe().rgb[0, 0, 0], 2)
            self.assertEqual(backend.step().code, "reset_required")
