"""One operator tick, a guarded actuator dispatch and a separate evaluation pass."""

from pathlib import Path
from time import perf_counter

from ..benchmark import EpisodeScorer
from ..kinematics import Rig
from ..paths import Assets
from ..control.fsm import PARK_M
from ..perception import CameraMeta, MarkerPerception, PerceptionResult, Status
from ..safety import SafetyDecision, control_context
from ..sim import OfflineBackend
from .controls import Input
from .motion import Motion
from .recorder import TrajectoryRecorder
from .schema import ARMS, Evaluation, camera_info


class Console:
    def __init__(self, backend, *, record=None, depth=True):
        self.backend = backend
        self.root = Path(record) if record is not None else Path.cwd() / "recordings"
        self.depth = depth
        self.recording = record is not None
        self.saved = []
        self.recorder = None
        self.synthetic = isinstance(backend, OfflineBackend)
        self.reset()

    def reset(self):
        self.close()
        obs = self.obs = self.backend.reset()
        h, w = obs.depth_m.shape
        calibration = None if self.synthetic else self.backend.home_calibration
        self.camera = (camera_info(w, h, metres_per_pixel=self.backend.metres_per_pixel)
                       if self.synthetic else camera_info(w, h, fov_deg=calibration["fov_deg"]))
        self.motion = Motion(Rig(Assets()), obs, self.camera, calibration)
        self.scorer = EpisodeScorer(self.backend)
        self.score = self.scorer.checkpoint()
        self.vision = MarkerPerception()
        self.fault = False
        self.last = SafetyDecision(True, "ready", "ok")
        self.recorder = TrajectoryRecorder(self.root, self.backend.encoder_names, self.camera,
                                            depth=self.depth,
                                            backend="synthetic" if self.synthetic else "coppeliasim")
        self.recorder.recording = self.recording

    def close(self):
        if self.recorder is not None:
            path = self.recorder.close()
            if path:
                self.saved.append(path)
                print(f"Saved {path}", flush=True)

    def tick(self, cmd: Input, *, timestamp_s=None):
        if cmd.reset:
            self.reset()
            return
        if cmd.events.count("f9") % 2:
            self.recording = self.recorder.toggle()
        if cmd.paused or self.fault:
            self.recorder.break_segment()
            return
        now = perf_counter() if timestamp_s is None else timestamp_s
        before = self.obs
        support = self.backend.support_status(cutting=self.motion.cutting)
        if support.code not in ("ok", "low_tension", "slip_psm1", "slip_psm3", "slip_both"):
            self.scorer.monitor_veto(support)
            self.last, self.fault = support, True
            return
        with control_context():
            requests, vector = self.motion.plan(cmd, before, support)
            # The marker estimator is calibrated only for the synthetic rail.
            estimate = (self.vision.estimate(before, camera_meta=CameraMeta(self.backend.metres_per_pixel))
                        if self.synthetic else PerceptionResult(Status.UNKNOWN))
        applied = [False] * len(ARMS)
        cutter = None
        decision = SafetyDecision(True, "checks passed", "ok")
        for action in requests:
            decision = self.backend.apply_action(action)
            self.motion.acknowledge(action, decision)
            if not decision.allowed:
                break
            applied[ARMS.index(action.arm)] = True
            if action.arm == "psm2":
                cutter = action
        # A previously committed hand still requires its protected physics tick.
        advanced = self.backend.step()
        if not advanced.allowed:
            decision, self.fault = advanced, True
        self.last = decision
        self.obs = self.backend.observe()
        self.scorer.record(estimate, before, cutter, self.obs, decision)
        positions = dict(zip(self.backend.encoder_names, self.obs.joint_positions, strict=True))
        parked = (abs(positions["psm2_joint7"] - PARK_M) < 1e-8
                  and positions["psm2_joint10"] == positions["psm2_joint11"] == 0)
        self.score = score = self.scorer.score(done=bool(self.synthetic and parked))
        if score.median_strain is None:
            raise ValueError("Missing evaluation strain")
        evaluation = Evaluation(score.cut_mm, score.median_strain, score.torn, score.verified_done)
        self.recorder.record(before, vector, decision, evaluation, applied=applied, timestamp_s=now)

    def display(self):
        """Human-only annotations. Never drawn into the recorded image buffer."""
        points = {}
        with control_context():
            self.motion._sense(self.obs)
            if self.synthetic:
                fix = self.vision.estimate(self.obs, camera_meta=CameraMeta(self.backend.metres_per_pixel))
                if fix.status is Status.VALID:
                    scale = self.backend.metres_per_pixel
                    points = {"tip": (20 + fix.tip_m / scale, 17),
                              "front": (20 + fix.front_m / scale, 23)}
            else:
                for arm in ARMS[:3]:
                    points[arm] = self.motion.project(self.motion._pose(arm)[:3, 3])
                for sign, label in ((-1, "L ref"), (1, "R ref")):
                    points[label] = self.motion.project(self.motion.centre + sign * .0105 * self.motion.outward)
        return dict(rgb=self.obs.rgb, marks=points, recording=self.recording,
                    steps=self.recorder.steps, wrist=self.motion.wrist, goal=self.motion.goal,
                    follow=self.motion.follow, decision=self.last.code, score=self.score,
                    fault=self.fault, saved=self.saved[-1] if self.saved else None)


def smoke(record, *, depth=True):
    """A deterministic keyboard trace through exactly the same console, without Tk."""
    backend = OfflineBackend()
    try:
        console = Console(backend, record=record, depth=depth)
        try:
            trace = [Input(events=("h",)), Input(events=("f",)), Input(events=("2",)),
                     Input(events=("h",)), Input(held=frozenset(("left",)))]
            trace += [Input(held=frozenset("o"))] * 15
            trace += [Input(events=("h",))] + [Input(held=frozenset("u"))] * 8
            for i, frame in enumerate(trace):
                console.tick(frame, timestamp_s=i / 20)
        finally:
            console.close()
        return console.saved[-1]
    finally:
        backend.close()
