"""Typed optical estimates. Missing measurements never stand in for zero progress."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from math import hypot, isclose
from typing import final

from ..kinematics.rcm import number
from ..safety import control_context
from ..sim.backend import SensorObservation


class Status(Enum):
    VALID = "valid"
    OCCLUDED = "occluded"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class PerceptionResult:
    """Positions along the optical guide, unit image direction, and a resolution bound."""

    status: Status
    tissue_visible: bool = False
    tool_visible: bool = False
    front_m: float | None = None
    tip_m: float | None = None
    direction: tuple[float, float] | None = None
    uncertainty_m: float | None = None

    def __post_init__(self):
        if (type(self.status) is not Status or type(self.tissue_visible) is not bool
                or type(self.tool_visible) is not bool):
            raise ValueError("Invalid status or visibility")
        values = self.front_m, self.tip_m, self.uncertainty_m
        if self.status is not Status.VALID:
            if any(x is not None for x in (*values, self.direction)):
                raise ValueError("Abstentions must not supply estimates")
            if self.status is Status.OCCLUDED and self.tool_visible and self.tissue_visible:
                raise ValueError("Use UNKNOWN for a hidden front in a visible scene")
            return
        if not (self.tissue_visible and self.tool_visible and all(map(number, values))
                and self.front_m >= 0 and self.uncertainty_m >= 0 and self.direction is not None):
            raise ValueError("Incomplete optical fix")
        axis = tuple(self.direction)
        if len(axis) != 2 or not all(map(number, axis)) or not isclose(hypot(*axis), 1.0):
            raise ValueError("Expected a unit image axis")
        object.__setattr__(self, "direction", axis)


class BasePerception(ABC):
    """Override the protected hooks. Both public entry points run as control."""

    @final
    def reset(self) -> None:
        with control_context():
            self._reset()

    def _reset(self) -> None:
        pass

    @final
    def estimate(self, obs: SensorObservation, *, camera_meta=None) -> PerceptionResult:
        with control_context():
            if type(obs) is not SensorObservation:
                raise TypeError("Expected a sensor observation")
            result = self._estimate(obs, camera_meta=camera_meta)
            if type(result) is not PerceptionResult:
                raise TypeError("Expected a perception result")
            return result

    @abstractmethod
    def _estimate(self, obs: SensorObservation, *, camera_meta) -> PerceptionResult:
        """Use only the current observation, sensor history and calibration."""
