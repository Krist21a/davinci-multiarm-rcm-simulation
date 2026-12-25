"""One operator tick, a guarded actuator dispatch and a separate evaluation pass."""

from math import degrees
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
        self._last_applied = (False,) * len(ARMS)
        self._strain_history = ([] if self.score.median_strain is None
                                else [round(float(self.score.median_strain), 4)])
        self._events = []
        self._veto_count = 0
        self.recorder = TrajectoryRecorder(self.root, self.backend.encoder_names, self.camera,
                                            depth=self.depth,
                                            backend="synthetic" if self.synthetic else "coppeliasim")
        self.recorder.recording = self.recording

    def _record_event(self, arms, decision, step):
        self._events.append({
            "step": int(step),
            "arms": list(arms) if arms else ["sys"],
            "code": str(decision.code),
            "reason": str(decision.reason),
            "allowed": bool(decision.allowed),
            "rolled_back": bool(decision.rolled_back),
        })
        if len(self._events) > 8:
            del self._events[:-8]

    def _arm_telemetry(self):
        """Pure-encoder per-arm telemetry for the display layer only."""
        pos = dict(zip(self.backend.encoder_names, self.obs.joint_positions, strict=True))
        rig = self.motion.rig
        rows = []
        for idx, arm in enumerate(ARMS):
            cfg = rig.arms[arm]
            depth_mm = float(pos[cfg["insertion_joint"]]) * 1000.0
            ins_min_mm = float(cfg["limits"]["insertion_min"]) * 1000.0
            ins_max_mm = float(cfg["limits"]["insertion_max"]) * 1000.0
            depth_ratio = max(0.0, min(1.0, (depth_mm - ins_min_mm) / max(1e-6, ins_max_mm - ins_min_mm)))
            if arm == "ecm":
                model = "RGB-D"
                jaw_ratio = None
                jaw_deg = None
            else:
                model = str(rig.roles["arms"][arm]["instrument"])
                total_rad = sum(float(pos[j]) for j in cfg["grip_joints"])
                limit_rad = float(rig.jaw_limit(arm))
                jaw_ratio = round(max(0.0, min(1.0, total_rad / limit_rad)) if limit_rad > 0 else 0.0, 3)
                jaw_deg = round(degrees(total_rad), 1)
            rows.append({
                "arm": arm,
                "model": model,
                "depth_mm": round(depth_mm, 1),
                "depth_ratio": round(depth_ratio, 3),
                "jaw_ratio": jaw_ratio,
                "jaw_deg": jaw_deg,
                "committed": bool(self._last_applied[idx]),
            })
        return rows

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
        step_num = self.recorder.steps + 1
        before = self.obs
        support = self.backend.support_status(cutting=self.motion.cutting)
        if support.code not in ("ok", "low_tension", "slip_psm1", "slip_psm3", "slip_both"):
            self.scorer.monitor_veto(support)
            self._veto_count += 1
            self._last_applied = (False,) * len(ARMS)
            self._record_event(("sys",), support, step_num)
            self.last, self.fault = support, True
            return
        with control_context():
            requests, vector = self.motion.plan(cmd, before, support)
            # The marker estimator is calibrated only for the synthetic rail.
            estimate = (self.vision.estimate(before, camera_meta=CameraMeta(self.backend.metres_per_pixel))
                        if self.synthetic else PerceptionResult(Status.UNKNOWN))
        req_arms = tuple(dict.fromkeys(action.arm for action in requests))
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
        self._last_applied = tuple(applied)
        # A previously committed hand still requires its protected physics tick.
        advanced = self.backend.step()
        if not advanced.allowed:
            decision, self.fault = advanced, True
        if not decision.allowed:
            self._veto_count += 1
        if requests or not decision.allowed or not advanced.allowed:
            self._record_event(req_arms, decision, step_num)
        self.last = decision
        self.obs = self.backend.observe()
        self.scorer.record(estimate, before, cutter, self.obs, decision)
        positions = dict(zip(self.backend.encoder_names, self.obs.joint_positions, strict=True))
        parked = (abs(positions["psm2_joint7"] - PARK_M) < 1e-8
                  and positions["psm2_joint10"] == positions["psm2_joint11"] == 0)
        self.score = score = self.scorer.score(done=bool(self.synthetic and parked))
        if score.median_strain is None:
            raise ValueError("Missing evaluation strain")
        self._strain_history.append(round(float(score.median_strain), 4))
        if len(self._strain_history) > 60:
            del self._strain_history[:-60]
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
                    follow=self.motion.follow, decision=self.last.code,
                    decision_reason=self.last.reason, decision_allowed=self.last.allowed,
                    decision_rolled_back=self.last.rolled_back, veto_count=self._veto_count,
                    score=self.score, arms=self._arm_telemetry(),
                    strain_history=list(self._strain_history), events=list(self._events),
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
