"""Closed-loop tests. All scenarios exercise the real shield on a synthetic plant."""

import inspect
import unittest
from dataclasses import replace
from unittest.mock import patch

from davinci_rcm.control import BilateralPolicy, CutTaskFSM, S
from davinci_rcm.episode import run_episode
from davinci_rcm.perception import MarkerPerception, PerceptionResult, Status
from davinci_rcm.safety import JawAction, SafetyDecision
from davinci_rcm.sim import OfflineBackend
from davinci_rcm.sim.offline import SCENARIOS, _Coupon


class SupervisorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {name: run_episode(name) for name in SCENARIOS}

    def test_fourteen_states_and_input_boundary(self):
        self.assertEqual([s.name for s in S], (
            "INIT LOCALIZE GRASP EXPOSE ALIGN CUT OCCLUDED CLEAR_VIEW RETRACT_ADJUST "
            "CAMERA_ADJUST RELOCALIZE RESUME DONE FAILED").split())
        self.assertEqual(set().union(*(set(e.path) for e in self.runs.values())), set(S))
        self.assertEqual(list(inspect.signature(CutTaskFSM.tick).parameters),
                         ["self", "vision", "encoders", "support", "last"])
        with self.assertRaises(TypeError):
            CutTaskFSM(control_source="truth")

    def test_nominal_and_all_eight_outcomes(self):
        self.assertEqual(set(self.runs), {"nominal", "occlusion_transient", "occlusion_persistent",
                                        "slip_regrasp", "slip_handover", "relax", "relax_large",
                                        "handover_tension"})
        nominal = self.runs["nominal"]
        self.assertEqual(nominal.path[:6], (S.INIT, S.LOCALIZE, S.GRASP, S.EXPOSE, S.ALIGN, S.CUT))
        self.assertEqual(nominal.path.count(S.CLEAR_VIEW), 3)
        for name, run in self.runs.items():
            with self.subTest(scenario=name):
                ok = name != "relax_large"
                self.assertEqual(run.path[-1], S.DONE if ok else S.FAILED)
                self.assertEqual(run.score.verified_done, ok)
                self.assertEqual(run.score.safety_vetoes, 0)
                self.assertEqual(run.score.cut_mm, 9. if ok else 3.)
                self.assertEqual(run.score.closed_withdrawal, ok)

    def test_transient_wait_persistent_requires_camera(self):
        for name in ("occlusion_transient", "occlusion_persistent"):
            path = self.runs[name].path
            i = path.index(S.OCCLUDED)
            self.assertNotIn(S.CUT, path[:i])
            self.assertEqual(path[i + 1], S.RESUME if name.endswith("transient") else S.CAMERA_ADJUST)
            self.assertLess(path.index(S.RESUME), path.index(S.CUT))

    def test_no_blind_closure_when_visibility_never_recovers(self):
        class Blind(MarkerPerception):
            def _estimate(self, obs, *, camera_meta):
                result = super()._estimate(obs, camera_meta=camera_meta)
                if result.tip_m is not None and result.tip_m > 0:
                    return PerceptionResult(Status.OCCLUDED)
                return result

        run = run_episode(perception=Blind())
        self.assertEqual(run.score.failure_reason, "camera_exhausted")
        self.assertNotIn(S.CUT, run.path)
        self.assertEqual(run.score.cut_mm, 0.)

    def test_no_repeated_bites_on_permanently_unknown_front(self):
        class Covered(MarkerPerception):
            def _reset(self):
                self.lost = False

            def _estimate(self, obs, *, camera_meta):
                result = super()._estimate(obs, camera_meta=camera_meta)
                self.lost |= result.status is Status.UNKNOWN
                return PerceptionResult(Status.UNKNOWN, True, True) if self.lost else result

        run = run_episode(perception=Covered())
        self.assertEqual(run.score.failure_reason, "clear_view_exhausted")
        self.assertEqual(run.path.count(S.CUT), 1)
        self.assertEqual(run.score.cut_mm, 3.)

    def test_reseat_exchange_and_post_exchange_retension(self):
        for name in ("slip_regrasp", "slip_handover", "handover_tension"):
            run = self.runs[name]
            i = run.path.index(S.RELOCALIZE)
            self.assertEqual(run.path[i:i + 3], (S.RELOCALIZE, S.RESUME, S.EXPOSE))
            self.assertEqual(run.handover, name != "slip_regrasp")
        post = self.runs["handover_tension"]
        self.assertLess(post.path.index(S.RELOCALIZE), post.path.index(S.RETRACT_ADJUST))
        self.assertEqual(post.pull_attempts, 3)

    def test_failed_transfer_never_resumes_or_counts_as_completed_handover(self):
        grip = _Coupon._grip

        def block_takeover(engine, arm):
            if arm != "psm3" or not engine.sheet.bites:
                grip(engine, arm)

        with patch.object(_Coupon, "_grip", block_takeover):
            run = run_episode("slip_handover")
        self.assertFalse(run.handover)
        self.assertEqual(run.score.failure_reason, "handover_failed")
        self.assertEqual(run.path.count(S.CUT), 1)
        self.assertFalse(run.score.verified_done)

    def test_relax_large_exhausts_unmodified_budget(self):
        self.assertEqual(self.runs["relax"].pull_attempts, 3)
        failed = self.runs["relax_large"]
        self.assertEqual(failed.pull_attempts, 4)
        self.assertEqual(failed.score.failure_reason, "retraction_exhausted")
        self.assertNotIn(S.DONE, failed.path)

    def test_bilateral_policy_uses_only_encoders_and_an_advisory(self):
        policy = BilateralPolicy(.0002, 4)
        q = {"psm1_joint7": .04, "psm3_joint7": .039}
        low = SafetyDecision(False, "low tension", "low_tension")
        pair = policy.adjust(low, q, 3, True)
        self.assertEqual([a.arm for a in pair], ["psm1", "psm3"])
        self.assertEqual([a.target[0] for a in pair], [1., -1.])
        for action in pair:
            self.assertAlmostEqual(q[action.arm + "_joint7"] - action.target[2], .0002)
        uneven = policy.adjust(low, q, 0, False, origin={"psm1": .0401, "psm3": .0392})
        self.assertAlmostEqual(uneven[0].target[2], .0399)
        self.assertEqual(uneven[1].target[2], .039)
        self.assertFalse(policy.adjust(SafetyDecision(True, "OK", "ok"), q, 3, False))
        with self.assertRaises(ValueError):
            policy.adjust(low, q, 4, False)

    def test_hard_loss_during_protected_tick_still_requires_reset(self):
        with OfflineBackend() as backend:
            for arm in ("psm1", "psm3"):
                self.assertTrue(backend.apply_action(JawAction(arm, 0.)))
            self.assertTrue(backend.apply_action(JawAction("psm2", .5)))

            def slip(engine):
                engine.signals = replace(engine.signals, contacts=(2, 4))

            with patch.object(_Coupon, "tick", slip):
                self.assertEqual(backend.step().code, "weak_grasp")
            self.assertEqual(backend.apply_action(JawAction("psm1", .5)).code, "reset_required")

    def test_monitor_failure_is_a_veto_before_the_first_write(self):
        with patch.object(_Coupon, "readings", side_effect=TimeoutError), \
                patch.object(_Coupon, "write") as write:
            run = run_episode()
        write.assert_not_called()
        self.assertEqual(run.score.failure_reason, "missing_reading")
        self.assertEqual(run.score.safety_vetoes, 1)

    def test_post_bite_collision_veto_restores_sheet_and_stops_controller(self):
        write = _Coupon.write

        def collide(engine, action):
            ok = write(engine, action)
            if engine.sheet.bites:
                engine.signals = replace(engine.signals, collision_free=False)
            return ok

        with patch.object(_Coupon, "write", collide):
            run = run_episode()
        self.assertEqual(run.path[-1], S.FAILED)
        self.assertEqual(run.score.failure_reason, "collision")
        self.assertEqual(run.score.safety_vetoes, 1)
        self.assertEqual(run.score.cut_mm, 0.)
