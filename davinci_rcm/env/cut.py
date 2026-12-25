"""One guarded, absolute command per transition. No dependency on Gymnasium."""

from threading import RLock
from time import perf_counter

from ..benchmark import EpisodeScore, EpisodeScorer
from ..benchmark.scorer import _OpticalEvidence
from ..control.fsm import PARK_M
from ..kinematics import ARMS, Rig
from ..paths import Assets, freeze
from ..perception import CameraMeta, MarkerPerception, PerceptionResult, Status
from ..safety import Action, JawAction, SafetyDecision, control_context
from ..safety.truth import require_independent_scoring
from ..sim import CoppeliaBackend, FakeBackend, OfflineBackend, SensorObservation

_POSE = ("shaft_yaw_deg", "shaft_pitch_deg", "insertion_m",
         "roll_rad", "wrist_pitch_rad", "wrist_yaw_rad")
_MASK = (False,) * len(ARMS)


def _info(decision, applied, step, start):
    # No arbitrary exception text, policy inputs, controller variables or score fields.
    safety = dict(allowed=decision.allowed, code=decision.code, rolled_back=decision.rolled_back)
    return dict(safety=safety, safety_allowed=decision.allowed, safety_code=decision.code,
                rolled_back=decision.rolled_back, action_applied=applied, step=step,
                timing_ms=(perf_counter() - start) * 1000, reward_mode="safety_only",
                task_scoring="score_episode_after_end")


class MultiArmCutEnv:
    """PSM1/2/3 and ECM. reset starts a new episode. close releases the private backend.

    Supply Action(arm, absolute_pose) or JawAction(arm, total_opening_rad).
    A rejection costs one attempt and -1 reward. Accepted requests cost zero.
    Only the post-episode scorer can certify structural completion.
    """

    def __init__(self, backend="offline", *, max_steps=400, scenario="nominal",
                 root=None, host="localhost", port=23000, timeout=10.):
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if backend not in ("offline", "fake", "coppeliasim"):
            raise ValueError("Expected offline, fake or coppeliasim")
        if backend != "offline" and scenario != "nominal":
            raise ValueError("Fault scenarios require the offline coupon")
        self.__lock = RLock()
        self.__root = Assets(root).root
        rig = Rig(Assets(self.__root))
        self.__target_mm = rig.task["cut"]["length_m"] * 1000
        self.__max_steps = max_steps
        self.__scenario = self.__active_scenario = scenario
        if backend == "offline":
            self.__backend = OfflineBackend(scenario, root=self.__root)
        elif backend == "fake":
            self.__backend = FakeBackend(root=self.__root)
        else:
            self.__backend = CoppeliaBackend(root=self.__root, host=host, port=port, timeout=timeout)
        specs = {}
        for arm in ARMS:
            limits = rig.limits(arm)
            specs[arm] = dict(pose_names=_POSE[:len(limits)], pose_bounds=limits,
                              opening_rad=None if arm == "ecm" else (0., rig.jaw_limit(arm)))
        self.__actions = freeze(specs)
        self.__obs_spec = None
        self.__state = "closed"
        self.__obs = None
        self.__estimator = MarkerPerception()

    @property
    def action_names(self):
        return _POSE + ("opening_rad",)

    @property
    def action_spec(self):
        return self.__actions

    @property
    def observation_spec(self):
        """Read-only shapes and dtypes after reset (live resolution is sensor-dependent)."""
        if self.__obs_spec is None:
            raise RuntimeError("Call reset() to obtain camera dimensions")
        return self.__obs_spec

    @property
    def encoder_names(self):
        return self.__backend.encoder_names

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[SensorObservation, dict]:
        """Fixtures are deterministic without random draws. Never reseed global RNGs."""
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError("Expected a nonnegative integer seed")
        if options is not None and (type(options) is not dict or set(options) - {"scenario"}):
            raise ValueError("Only an offline scenario override is supported")
        with self.__lock:
            start = perf_counter()
            offline = isinstance(self.__backend, OfflineBackend)
            if options and not offline:
                raise ValueError("Scenario overrides require the offline coupon")
            scenario = (options or {}).get("scenario", self.__scenario)
            replacement = None
            if offline and scenario != self.__active_scenario:
                replacement = OfflineBackend(scenario, root=self.__root)
            self.close()
            if replacement is not None:
                self.__backend = replacement
                self.__active_scenario = scenario
            obs = self.__backend.reset()
            self.__obs = obs
            self.__obs_spec = freeze({
                name: dict(shape=getattr(obs, name).shape, dtype=str(getattr(obs, name).dtype))
                for name in ("rgb", "depth_m", "joint_positions")
            })
            self.__estimator.reset()
            self.__meta = CameraMeta(self.__backend.metres_per_pixel) if offline else None
            self.__evidence = _OpticalEvidence(self.encoder_names, self.__target_mm, PARK_M)
            self.__steps, self.__failure, self.__state = 0, None, "running"
            return obs, _info(SafetyDecision(True, "reset", "ok"), _MASK, 0, start)

    def step(self, action: Action | JawAction) -> tuple[SensorObservation, float, bool, bool, dict]:
        """Rejected commands never advance physics. Committed writes get one protected tick."""
        with self.__lock, control_context():
            if self.__state != "running":
                raise RuntimeError("Call reset() before stepping a new episode")
            start = perf_counter()
            before = self.__obs
            vision = (self.__estimator.estimate(before, camera_meta=self.__meta)
                      if self.__meta is not None else PerceptionResult(Status.UNKNOWN))
            # Malformed inputs also take this route. Never dispatch an arm outside the shield.
            decision = self.__backend.apply_action(action)
            applied = _MASK
            if decision.allowed:
                applied = tuple(arm == action.arm for arm in ARMS)
                decision = self.__backend.step()
                if not decision.allowed:
                    self.__failure = decision.code
            if self.__backend.reset_required:
                self.__failure = decision.code
            try:
                obs = self.__backend.observe()
            except Exception:
                self.close()
                raise
            self.__obs = obs
            self.__evidence.record(vision, before, action, obs, decision)
            self.__steps += 1
            terminated = self.__failure is not None or self.__evidence.confirmed
            truncated = not terminated and self.__steps >= self.__max_steps
            if terminated or truncated:
                self.__state = "ended"
            reward = 0.0 if decision.allowed else -1.0
            return obs, reward, terminated, truncated, _info(decision, applied, self.__steps, start)

    def score_episode(self) -> EpisodeScore:
        """Only after termination/truncation and before the next reset or close."""
        require_independent_scoring()
        with self.__lock:
            if self.__state != "ended":
                raise RuntimeError("Scoring requires an ended episode before reset or close")
            scorer = EpisodeScorer(self.__backend, root=self.__root, park_m=PARK_M,
                                   _evidence=self.__evidence)
            return scorer.score(done=self.__evidence.confirmed, failure_reason=self.__failure)

    def close(self) -> None:
        with self.__lock:
            self.__state = "closed"
            self.__obs = self.__obs_spec = None
            self.__backend.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
