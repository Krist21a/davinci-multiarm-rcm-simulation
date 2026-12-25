"""Autonomous demonstration. The independent evaluator never feeds the controller."""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import perf_counter
from types import MappingProxyType, SimpleNamespace

from .benchmark import EpisodeScore, EpisodeScorer
from .control import S, TERMINAL, CutTaskFSM
from .control.fsm import PARK_M
from .kinematics import ARMS, Rig
from .paths import Assets
from .perception import BasePerception, CameraMeta, MarkerPerception
from .perception.guide import PerspectiveCoupon
from .safety import JawAction, SafetyDecision, control_context
from .sim import OfflineBackend
from .teleop import Evaluation, TrajectoryRecorder, camera_info
from .teleop.motion import Motion
from .teleop.schema import AUTONOMOUS


@dataclass(frozen=True, slots=True)
class Episode:
    path: tuple[S, ...]
    ticks: int
    handover: bool
    pull_attempts: int
    score: EpisodeScore
    recording: Path | None = None


class _LiveFSM(CutTaskFSM):
    """The live retractors must approach their marks before attempting to close."""

    def __init__(self, motion, *, root):
        super().__init__(root=root)
        self._motion = motion
        self._grip = Assets(root).config("task/bilateral_grip_v1.json")
        self._arms = iter(("psm1", "psm3"))
        self._arm = next(self._arms)
        self._moves = 0

    def _grasp(self, q):
        if self._arm is None:
            return self._go(S.EXPOSE)
        arm = self._arm
        if q[arm + "_joint10"] + q[arm + "_joint11"] < .05:
            return JawAction(arm, self._grip["open_rad"])
        action = self._motion.approach(arm)
        if action is not None:
            self._moves += 1
            if self._moves > 16:
                return self.fail("approach_exhausted")
            return action
        self._moves = 0
        self._arm = next(self._arms, None)
        return JawAction(arm, self._grip["arms"][arm]["close_rad"])


class _DemoTrace:
    """Keep one transition pending until the next decision establishes terminal status."""

    def __init__(self, stack, directory, backend, obs, scenario, root):
        synthetic = isinstance(backend, OfflineBackend)
        calibration = None if synthetic else backend.home_calibration
        h, w = obs.depth_m.shape
        camera = (camera_info(w, h, metres_per_pixel=backend.metres_per_pixel) if synthetic
                  else camera_info(w, h, fov_deg=calibration["fov_deg"]))
        self.motion = Motion(Rig(Assets(root)), obs, camera, calibration)
        self.writer = stack.enter_context(TrajectoryRecorder(
            directory, backend.encoder_names, camera, source=AUTONOMOUS, scenario=scenario,
            backend="synthetic" if synthetic else "coppeliasim"))
        self.pending = None

    def stage(self, obs, action, dispatch, decision, clock):
        with control_context():
            vector = self.motion.encode_request(obs, action)
            applied = action is not None and dispatch.allowed
            mask = tuple(applied and action.arm == arm for arm in ARMS)
            if applied:
                self.motion.acknowledge(action, dispatch)
        self.pending = obs, vector, decision, mask, clock

    def flush(self, score):
        if self.pending is None:
            return
        obs, vector, decision, mask, clock = self.pending
        if score.median_strain is None:
            raise ValueError("Missing score-channel strain")
        evaluation = Evaluation(score.cut_mm, score.median_strain, score.torn, score.verified_done)
        self.writer.record(obs, vector, decision, evaluation, applied=mask, timestamp_s=clock)
        self.pending = None


def run_episode(scenario="nominal", *, perception: BasePerception | None = None, root=None,
                backend="offline", record=None, exe=None, port=25670) -> Episode:
    """Run the marked rail, or an isolated live instance with fail-closed visual gating."""
    estimator = MarkerPerception() if perception is None else perception
    live_motion = None
    with ExitStack() as stack:
        if backend == "offline":
            world = OfflineBackend(scenario, root=root)
            stack.callback(world.close)
            meta = CameraMeta(world.metres_per_pixel)
        elif backend == "coppeliasim":
            if scenario != "nominal" or perception is not None:
                raise ValueError("Injected scenarios and rail perception require the offline backend")
            from .teleop.session import dedicated

            args = SimpleNamespace(offline=False, exe=exe, port=port)
            world = stack.enter_context(dedicated(args, Event(), root=root))
            estimator = PerspectiveCoupon()
            meta = None
        else:
            raise ValueError("Unknown demonstration backend")
        obs = world.reset()
        if backend == "coppeliasim":
            calibration = getattr(world, "home_calibration", None)
            if calibration is not None:
                h, w = obs.depth_m.shape
                camera = camera_info(w, h, fov_deg=calibration["fov_deg"])
                assets = Assets(root)
                camera["far_m"] = assets.config("endoscope/endoscope.json")["camera"]["far_m"]
                live_motion = Motion(Rig(assets), obs, camera, calibration)
        scorer = EpisodeScorer(world, park_m=PARK_M, root=root)
        trace = _DemoTrace(stack, record, world, obs, scenario, root) if record is not None else None
        with control_context():
            fsm = _LiveFSM(live_motion, root=root) if live_motion else CutTaskFSM(root=root)
            estimator.reset()
        last = SafetyDecision(True, "reset", "ok")
        while fsm.state not in TERMINAL:
            support = world.support_status(cutting=fsm.cutting)
            with control_context():
                if live_motion is not None:
                    meta = live_motion.guide_view(obs)
                vision = estimator.estimate(obs, camera_meta=meta)
                encoders = MappingProxyType(dict(zip(world.encoder_names, obs.joint_positions, strict=True)))
                action = fsm.tick(vision, encoders, support, last)
            if fsm.state in TERMINAL:
                if not support.allowed and fsm.reason == support.code:
                    scorer.monitor_veto(support)
                break
            if trace and trace.pending is not None:
                trace.flush(scorer.checkpoint())
            clock = perf_counter()
            dispatch = world.apply_action(action) if action is not None else last
            if live_motion is not None and action is not None:
                live_motion.acknowledge(action, dispatch)
            last = world.step() if dispatch.allowed else dispatch
            after = world.observe()
            scorer.record(vision, obs, action, after, last)
            if trace:
                trace.stage(obs, action, dispatch, last, clock)
            if not last.allowed:
                with control_context():
                    fsm.fail(last.code)
            obs = after
        reason = fsm.reason
        if backend == "coppeliasim" and fsm.state is S.DONE:
            reason = "unverified_live_optics"
        score = scorer.score(done=fsm.state is S.DONE, failure_reason=reason)
        saved = None
        if trace:
            trace.flush(score)
            saved = trace.writer.close()
        return Episode(tuple(fsm.path), fsm.ticks, fsm.handover,
                       fsm.attempts[S.RETRACT_ADJUST], score, saved)
