"""Observation boundary shared by simulation backends."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class SensorObservation:
    """One camera and encoder sample. Structural state belongs to the scorer."""

    rgb: NDArray[np.uint8]
    depth_m: NDArray[np.float32]
    joint_positions: NDArray[np.float64]


class SimBackend(ABC):
    """Only the observation contract is defined until shielded actions are available."""

    @abstractmethod
    def observe(self) -> SensorObservation:
        """Read synchronized RGB-D and joint encoders without advancing the scene."""
