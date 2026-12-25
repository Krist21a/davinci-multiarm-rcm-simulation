"""Bounded paired pull and reseat helpers. No mesh, scenario or adapter input."""

from dataclasses import dataclass

from ..kinematics.rcm import number
from ..safety import Action, SafetyDecision

RETRACTORS = ("psm1", "psm3")


def pose(arm, insertion, yaw=0.):
    """Absolute targets for the synthetic straight rail and the ECM."""
    return Action(arm, (yaw, 0., insertion) + (() if arm == "ecm" else (0., 0., 0.)))


@dataclass(frozen=True, slots=True)
class BilateralPolicy:
    step_m: float
    attempts: int

    def __post_init__(self):
        if (not number(self.step_m) or self.step_m <= 0
                or type(self.attempts) is not int or self.attempts < 1):
            raise ValueError("Invalid retraction budget")

    def adjust(self, support: SafetyDecision, q, used: int, exchanged: bool, *, origin=None):
        """Quantized feedback. Stop in band, cap both rate and cumulative travel."""
        if support.allowed and support.code == "ok":
            return ()
        if (support.allowed or support.code != "low_tension" or type(used) is not int
                or not 0 <= used < self.attempts):
            raise ValueError("No safe pull available")
        pair = []
        for arm, side in zip(RETRACTORS, (1., -1.), strict=True):
            current = q[arm + "_joint7"]
            if not number(current):
                raise ValueError("Invalid retractor encoder")
            # Use encoder travel as feedback, never the numerical strain. Keep
            # both arms on the same schedule even if one has advanced farther.
            delta = self.step_m
            if origin is not None:
                requested = (used + 1) * self.step_m
                error = requested - (origin[arm] - current)
                if not number(error):
                    raise ValueError("Invalid pull reference")
                delta = 0. if error <= 1e-9 else min(error, self.step_m)
            pair.append(pose(arm, current - delta, side if exchanged else 0.))
        return tuple(pair)

    @staticmethod
    def reseat(arm, q):
        """One bounded reseat on the current side before requesting a transfer."""
        if arm not in RETRACTORS or not number(q[arm + "_joint7"]):
            raise ValueError("Invalid grasp")
        return pose(arm, q[arm + "_joint7"] + .0001)
