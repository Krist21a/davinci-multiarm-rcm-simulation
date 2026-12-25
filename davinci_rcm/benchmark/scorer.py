"""Independent scoring of a uniform 24 x 14 coupon. No control decisions."""

from dataclasses import dataclass

from ..kinematics.rcm import number
from ..paths import Assets
from ..perception import PerceptionResult, Status
from ..safety import Action, JawAction, SafetyDecision
from ..sim import SensorObservation, SimBackend
from ..tissue.pbd import H, NU, NV, broken_edges, centre_band


@dataclass(frozen=True, slots=True)
class EpisodeScore:
    cut_mm: float
    target_mm: float
    overcut_mm: float
    off_axis_edges: int
    torn: int
    verified_done: bool
    failure_reason: str | None
    safety_vetoes: int
    material_complete: bool
    visual_confirmed: bool
    closed_withdrawal: bool
    median_strain: float | None = None


def _damage(table):
    broken = broken_edges(table)
    prefix = 0
    axis = set()
    for row in range(NV - 1):
        band = centre_band(row)
        axis.update(band)
        if row == prefix and broken.issuperset(band):
            prefix += 1
    # Include isolated damage beyond the intact prefix, even one diagonal.
    farthest = max((min(NV - 1, a // NU + 1) for a, b in broken), default=0)
    return prefix * (H * 1000), farthest * (H * 1000), len(broken - axis)


class _OpticalEvidence:
    """Constant-size sensor history. No engine or scoring channel is accessible here."""

    def __init__(self, names, target_mm, park_m):
        self._names, self._target, self._park = names, target_mm, park_m
        self._closure = self._visual = self._withdrawn = False

    @property
    def confirmed(self):
        return bool(self._visual and self._withdrawn)

    def record(self, vision, before, action, after, decision):
        if not decision.allowed:
            return
        pre = dict(zip(self._names, before.joint_positions, strict=True))
        post = dict(zip(self._names, after.joint_positions, strict=True))
        jaws = ("psm2_joint10", "psm2_joint11")
        closed = all(post[k] == 0 for k in jaws)
        if not closed:
            self._closure = self._visual = self._withdrawn = False
            return
        if isinstance(action, JawAction) and action.arm == "psm2":
            self._closure = action.opening_rad == 0 and all(pre[k] > 0 for k in jaws)
            self._visual = self._withdrawn = False
            return
        if not self._closure or not all(pre[k] == 0 for k in jaws):
            return
        fix = (vision.status is Status.VALID
               and vision.front_m * 1000 >= self._target - 1e-9)
        if fix:
            self._visual = True
        if isinstance(action, Action) and action.arm == "psm2":
            self._withdrawn = bool(fix and post["psm2_joint7"] < pre["psm2_joint7"]
                                   and abs(post["psm2_joint7"] - self._park) <= 1e-8)


class EpisodeScorer:
    """One reset-bound channel. Record sensor and interlock evidence outside control."""

    def __init__(self, backend: SimBackend, *, park_m: float = .031, root=None, _evidence=None):
        self.__truth = backend.scoring_channel()
        if not number(park_m) or park_m < 0:
            raise ValueError("Invalid withdrawal reference")
        self._park = park_m
        self._names = backend.encoder_names
        self._target = Assets(root).config("task/cut_task.json")["cut"]["length_m"] * 1000
        self._monitor_vetoes = 0
        self._evidence = _evidence or _OpticalEvidence(self._names, self._target, self._park)

    def monitor_veto(self, decision: SafetyDecision) -> None:
        """A hard stop before dispatch is separate from backend write/tick vetoes."""
        with self.__truth.purpose("scorer"):
            if decision.allowed:
                raise ValueError("Expected a veto")
            self._monitor_vetoes += 1

    def record(self, vision: PerceptionResult, before: SensorObservation,
               action: Action | JawAction | None, after: SensorObservation,
               decision: SafetyDecision) -> None:
        """Credit only a *later* visual fix followed by a checked, closed retreat."""
        with self.__truth.purpose("scorer"):
            self._evidence.record(vision, before, action, after, decision)

    def checkpoint(self) -> EpisodeScore:
        return self.score(done=False)

    def score(self, *, done: bool, failure_reason: str | None = None) -> EpisodeScore:
        with self.__truth.purpose("scorer"):
            snapshot = self.__truth.read()
        cut, farthest, off_axis = _damage(snapshot["constraints"])
        torn = snapshot["torn"]
        if type(torn) is not int or torn < 0:
            raise ValueError("Invalid tear count")
        vetoes = snapshot["safety_vetoes"] + self._monitor_vetoes
        q = dict(zip(self._names, snapshot["joint_positions"], strict=True))
        visual = self._evidence._visual
        withdrawn = bool(self._evidence._withdrawn and q["psm2_joint10"] == q["psm2_joint11"] == 0
                         and abs(q["psm2_joint7"] - self._park) <= 1e-8)
        overcut = max(0., farthest - self._target)
        complete = cut >= self._target
        # Exact length for verification, even inside the broader actuation envelope.
        failures = (
            (vetoes, "safety_veto"), (torn, "tear"), (off_axis, "off_axis"),
            (overcut, "overcut"), (not complete, "incomplete_cut"),
            (not visual, "visual_unconfirmed"),
            (not withdrawn, "withdrawal_unconfirmed"), (done is not True, "not_done"),
        )
        reason = failure_reason or next((name for issue, name in failures if issue), None)
        return EpisodeScore(cut, self._target, overcut, off_axis, torn, reason is None,
                            reason, vetoes, complete, visual, withdrawn,
                            snapshot.get('median_strain'))
