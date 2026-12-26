"""Engine-independent, guarded lifecycle for a dedicated simulation instance."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from threading import RLock
from typing import Protocol, final

import numpy as np
from numpy.typing import NDArray

from ..kinematics import Rig
from ..paths import Assets
from ..safety import Action, GroundTruth, JawAction, SafetyDecision, SafetyShield
from ..safety.shield import Readings


@dataclass(frozen=True, slots=True)
class SensorObservation:
    """Top-down RGB, registered depth in metres, raw joint encoders in encoder_names order."""

    rgb: NDArray[np.uint8]
    depth_m: NDArray[np.float32]
    joint_positions: NDArray[np.float64]

    def __post_init__(self):
        for name, dtype in (("rgb", np.uint8), ("depth_m", np.float32), ("joint_positions", np.float64)):
            a = np.asarray(getattr(self, name))
            if a.dtype != dtype or not a.size:
                raise ValueError(f"Invalid {name}")
            # A full C-layout view over immutable bytes (e.g. a GL readback)
            # already owns a safe snapshot. Always construct fresh metadata.
            # Slices, mutable owners and merely read-only flags still need a copy.
            owner = a.base
            if type(owner) is not bytes or not a.flags.c_contiguous or a.nbytes != len(owner):
                owner = a.tobytes()
            frozen = np.ndarray(a.shape, dtype=dtype, buffer=owner)
            # uint8 is finite. Reductions propagate NaNs and avoid temporary
            # full-frame boolean masks when validating the metric depth.
            if name == "depth_m":
                if not (frozen.min() >= 0 and frozen.max() < np.inf):
                    raise ValueError("Invalid depth_m")
            elif name == "joint_positions" and not np.isfinite(frozen).all():
                raise ValueError("Invalid joint_positions")
            object.__setattr__(self, name, frozen)
        if (self.depth_m.ndim != 2 or self.rgb.shape != (*self.depth_m.shape, 3)
                or self.joint_positions.ndim != 1):
            raise ValueError("Inconsistent sensor dimensions")


class _Engine(Protocol):
    """Trusted adapter port. Never returned to policies."""

    def open(self) -> None: ...
    def observe(self) -> SensorObservation: ...
    def readings(self) -> Readings: ...
    def structure(self) -> dict: ...
    def score_structure(self) -> dict: ...
    def begin(self, action) -> bool: ...
    def write(self, action) -> bool: ...
    def commit(self) -> bool: ...
    def rollback(self) -> bool: ...
    def tick(self) -> None: ...
    def close(self) -> None: ...


class SimBackend(ABC):
    """Adapters supply a private engine. All public writes go through the same shield."""

    @abstractmethod
    def __init__(self, factory, *, root=None):
        self.__assets = Assets(root)
        self.__rig = Rig(self.__assets)
        self.__factory = factory
        self.__lock = RLock()
        self.__engine: _Engine | None = None
        self.__shield: SafetyShield | None = None

    @property
    def encoder_names(self) -> tuple[str, ...]:
        """PSM1/2/3 then ECM. Setup joints, insertion (m), wrist and jaw leaves (rad)."""
        return self.__rig.encoders

    @final
    def reset(self) -> SensorObservation:
        with self.__lock:
            self.close()
            engine = self.__factory(self.__assets, self.__rig)
            try:
                engine.open()
                self.__shield = SafetyShield(self.__rig, engine, self.__lock)
                self.__vetoes = 0
                self.__engine = engine
                return self.observe()
            except BaseException:
                self.__engine = self.__shield = None
                engine.close()
                raise

    @final
    def observe(self) -> SensorObservation:
        with self.__lock:
            if self.__engine is None:
                raise RuntimeError("Call reset() before observing")
            obs = self.__engine.observe()
            if type(obs) is not SensorObservation or len(obs.joint_positions) != len(self.encoder_names):
                raise ValueError("Unexpected observation contract")
            return obs

    @final
    def scoring_channel(self) -> GroundTruth:
        """Bind an independent read-only source to this reset, never expose the port."""
        def snapshot():
            with self.__lock:
                if self.__engine is None or self.__engine is not bound:
                    raise RuntimeError("Expired scoring channel")
                return dict(self.__engine.score_structure(), safety_vetoes=self.__vetoes,
                            joint_positions=self.observe().joint_positions)

        channel = GroundTruth(snapshot, scorer_only=True)
        with channel.purpose("scorer"), self.__lock:
            if self.__engine is None:
                raise RuntimeError("Call reset() before scoring")
            bound = self.__engine
        return channel

    @property
    @final
    def reset_required(self) -> bool:
        with self.__lock:
            return self.__shield is None or self.__shield.reset_required

    @final
    def support_status(self, *, cutting: bool) -> SafetyDecision:
        with self.__lock:
            if self.__shield is None:
                return SafetyDecision(False, "reset required", "reset_required")
            return self.__shield.support_status(cutting=cutting)

    @final
    def check_command(self, action: Action | JawAction) -> SafetyDecision:
        with self.__lock:
            if self.__shield is None:
                return SafetyDecision(False, "reset required", "reset_required")
            return self.__shield.check_command(action)

    @final
    def apply_action(self, action: Action | JawAction) -> SafetyDecision:
        with self.__lock:
            if self.__shield is None:
                return SafetyDecision(False, "reset required", "reset_required")
            decision = self.__shield.guard_step(action)
            self.__vetoes += int(not decision.allowed)
            return decision

    @final
    def step(self, n=1) -> SafetyDecision:
        if type(n) is not int or n < 1:
            raise ValueError("Expected a positive integer number of ticks")
        with self.__lock:
            if self.__shield is None:
                return SafetyDecision(False, "reset required", "reset_required")
            decision = self.__shield._advance(n)
            self.__vetoes += int(not decision.allowed)
            return decision

    @final
    def close(self) -> None:
        with self.__lock:
            engine, self.__engine, self.__shield = self.__engine, None, None
            if engine is not None:
                engine.close()

    def __enter__(self):
        self.reset()
        return self

    def __exit__(self, *exc):
        self.close()
