"""Fail-closed transaction coordinator. Only this object holds the actuator port."""

from dataclasses import dataclass, replace
from decimal import Decimal
from threading import RLock

from ..kinematics import ARMS, role_matches, within_limits
from ..kinematics.rcm import number
from .truth import GroundTruth, Veto


@dataclass(frozen=True, slots=True)
class Action:
    """PSM absolute six-axis pose or ECM three-axis pose. No caller-supplied safety flags."""

    arm: str
    target: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, "target", tuple(self.target))


@dataclass(frozen=True, slots=True)
class JawAction:
    """Absolute total jaw opening in radians, not a single leaf angle."""

    arm: str
    opening_rad: float


@dataclass(frozen=True, slots=True)
class SafetyDecision:
    allowed: bool
    reason: str
    code: str
    rolled_back: bool = False

    def __bool__(self):
        return self.allowed


@dataclass(frozen=True, slots=True)
class Readings:
    """Trusted measurements in ARMS order. No permissive defaults."""

    joints_ok: bool
    collision_free: bool
    drift_m: tuple[float, ...]
    identified: tuple[str, ...]


def _deny(code):
    return SafetyDecision(False, code.replace("_", " "), code)


_OK = SafetyDecision(True, "checks passed", "ok")


class SafetyShield:
    """A preflight result is advisory. Every write rechecks under the same lifecycle lock."""

    def __init__(self, rig, port, lock=None):
        self.__rig = rig
        self.__port = port
        self.__lock = lock if lock is not None else RLock()
        self.__truth = GroundTruth(lambda: port.structure())
        task = rig.task
        self.__minimum = task["grasp"]["min_nodes"]
        self.__max_strain = task["tension"]["high_strain"]
        length, extra = task["cut"]["length_m"], task["cut"]["max_overcut_m"]
        if (type(self.__minimum) is not int or self.__minimum < 1
                or not all(number(x) and x >= 0 for x in (self.__max_strain, length, extra))
                or length <= 0 or not number(length + extra)):
            raise ValueError("Invalid safety envelope")
        self.__maximum = float(Decimal(str(length)) + Decimal(str(extra)))
        self.__support_required = False
        self.__awaiting_tick = False
        self.__fault = False

    @property
    def reset_required(self) -> bool:
        """Latched damage/transport failure. A rolled-back rejection alone does not latch."""
        with self.__lock:
            return self.__fault

    def support_status(self, *, cutting: bool) -> SafetyDecision:
        """Advisory only. Expose recovery signals without numerical tissue telemetry."""
        with self.__lock:
            key = "low_strain_after_cut_start" if cutting else "low_strain"
            low = self.__rig.task["tension"].get(key)
            if type(cutting) is not bool or not number(low) or not 0 <= low < self.__max_strain:
                return _deny("missing_reading")
            return self.__state(self.__support_required, low_strain=low)

    def __state(self, support, *, low_strain=None):
        if self.__fault:
            return _deny("reset_required")
        try:
            s = self.__port.readings()
            if (type(s) is not Readings or type(s.joints_ok) is not bool
                    or type(s.collision_free) is not bool or len(s.drift_m) != len(ARMS)
                    or len(s.identified) != len(ARMS)
                    or not all(number(x) and x >= 0 for x in s.drift_m)):
                return _deny("missing_reading")
            if not s.joints_ok:
                return _deny("joint_limit")
            if not s.collision_free:
                return _deny("collision")
            if max(s.drift_m) > 0.0005:
                return _deny("rcm_drift")
            if not all(role_matches(self.__rig, a, m)
                       for a, m in zip(ARMS, s.identified, strict=True)):
                return _deny("instrument_role")
            with self.__truth.purpose("safety_monitor"):
                veto = self.__truth.monitor(minimum=self.__minimum, maximum_m=self.__maximum,
                                            max_strain=self.__max_strain, require_support=support,
                                            low_strain=low_strain)
            return _OK if veto is Veto.CLEAR else _deny(veto.value)
        except Exception:
            return _deny("missing_reading")

    def check_command(self, action) -> SafetyDecision:
        with self.__lock:
            try:
                if type(action) not in (Action, JawAction) or type(action.arm) is not str or action.arm not in ARMS:
                    return _deny("invalid_action")
                if type(action) is Action:
                    valid = within_limits(action.target, self.__rig.limits(action.arm))
                else:
                    valid = (action.arm != "ecm" and number(action.opening_rad)
                             and 0 <= action.opening_rad <= self.__rig.jaw_limit(action.arm))
                if not valid:
                    return _deny("joint_limit")
                # Allow the retractors to acquire the sheet before any cutter movement.
                return self.__state(self.__support_required or action.arm == "psm2")
            except Exception:
                return _deny("missing_reading")

    def guard_step(self, action) -> SafetyDecision:
        """Tentatively actuate while paused. Verify readback before releasing the checkpoint."""
        with self.__lock:
            decision = self.check_command(action)
            if not decision.allowed:
                return decision
            try:
                if self.__port.begin(action) is not True:
                    return _deny("checkpoint_failed")
            except Exception:
                self.__fault = True
                return _deny("checkpoint_failed")
            try:
                if self.__port.write(action) is not True:
                    decision = _deny("actuator_refused")
                else:
                    # A deliberate grasper release ends support monitoring only after
                    # at least one checked physics tick since the last cutter command.
                    release = (isinstance(action, JawAction) and action.arm in ("psm1", "psm3")
                               and action.opening_rad > 0 and not self.__awaiting_tick)
                    support = (self.__support_required and not release) or action.arm == "psm2"
                    decision = self.__state(support)
                    if decision.allowed:
                        if self.__port.commit() is True:
                            self.__support_required = support
                            self.__awaiting_tick |= action.arm == "psm2"
                            return decision
                        decision = _deny("commit_failed")
            except Exception:
                decision = _deny("actuator_error")
            try:
                if self.__port.rollback() is True:
                    return replace(decision, rolled_back=True)
            except Exception:
                pass
            self.__fault = True
            return _deny("rollback_failed")

    def _advance(self, n):
        """Time cannot be undone. Stop at the first unsafe tick and require reset."""
        with self.__lock:
            decision = self.__state(self.__support_required)
            if not decision.allowed:
                return decision
            for _ in range(n):
                try:
                    self.__port.tick()
                    decision = self.__state(self.__support_required)
                except Exception:
                    decision = _deny("step_failed")
                if not decision.allowed:
                    self.__fault = True
                    break
            if decision.allowed:
                self.__awaiting_tick = False
            return decision
