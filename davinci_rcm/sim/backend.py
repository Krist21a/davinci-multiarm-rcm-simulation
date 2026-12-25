"""Engine-independent, guarded lifecycle for a dedicated simulation instance."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from threading import RLock
from typing import Protocol, final

import numpy as np
from numpy.typing import NDArray

from ..kinematics import Rig
from ..paths import Assets
from ..safety import Action, JawAction, SafetyDecision, SafetyShield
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
            if a.dtype != dtype or not a.size or not np.isfinite(a).all():
                raise ValueError(f"Invalid {name}")
            # A bytes owner prevents re-enabling WRITEABLE or mutating backend state via a view.
            object.__setattr__(self, name, np.frombuffer(a.tobytes(), dtype=dtype).reshape(a.shape))
        if (self.depth_m.ndim != 2 or self.rgb.shape != (*self.depth_m.shape, 3)
                or (self.depth_m < 0).any() or self.joint_positions.ndim != 1):
            raise ValueError("Inconsistent sensor dimensions")


class _Engine(Protocol):
    """Trusted adapter port. Never returned to policies."""

    def open(self) -> None: ...
    def observe(self) -> SensorObservation: ...
    def readings(self) -> Readings: ...
    def structure(self) -> dict: ...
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
            return self.__shield.guard_step(action)

    @final
    def step(self, n=1) -> SafetyDecision:
        if type(n) is not int or n < 1:
            raise ValueError("Expected a positive integer number of ticks")
        with self.__lock:
            if self.__shield is None:
                return SafetyDecision(False, "reset required", "reset_required")
            return self.__shield._advance(n)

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
