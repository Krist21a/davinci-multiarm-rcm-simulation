"""Read-only per-arm increment on an admitted optical recovery sample; no actuator API."""
import math
from types import MappingProxyType

from m6_hinge_feedback import pull_step


LIMITS = MappingProxyType(dict(deadband_m=.00012, kp=1.5, updates=4, max_step_m=.0006,
                               max_slew_m=.00015, travel_per_arm_m=.0015))


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(v):
    return type(v) in (float, int) and math.isfinite(v)


def propose(d, travel, completed):
    """A zero is an in-band hold, never a certificate or withdrawal permit."""
    _require(type(completed) is int and 0 <= completed <= LIMITS["updates"], "invalid correction count")
    _require(_number(travel) and 0 <= travel <= LIMITS["travel_per_arm_m"] and
             travel <= completed * LIMITS["max_step_m"] and (travel == 0) == (completed == 0),
             "inconsistent per-arm travel")
    band = LIMITS["deadband_m"]
    _require(_number(d) and d >= -band, "invalid deficit or optical span above loaded band")
    if d <= band:
        return 0.
    _require(completed < LIMITS["updates"], "correction budget exhausted")
    old = pull_step(d, travel, LIMITS)
    step = min(old, d - band/2) if completed == 2 else old
    _require(0 < step <= old <= min(LIMITS["max_step_m"], LIMITS["travel_per_arm_m"]-travel),
             "invalid correction increment")
    return step


def guarded_proposal(d, travel, completed, *, tick, expected_tick, previous_tick, closed, guard_ok, partial):
    _require(closed is True and guard_ok is True and partial is False, "closed hold or guard not established")
    _require(all(type(t) is int for t in (tick, expected_tick, previous_tick)) and
             0 <= previous_tick < tick == expected_tick, "stale or unbound work exposure")
    return propose(d, travel, completed)


def accepted_total(step, commands):
    """Validate a recorded prior batch before counting it as completed; never dispatch."""
    _require(_number(step) and 0 < step <= LIMITS["max_step_m"], "invalid prior increment")
    microsteps = math.ceil(step/LIMITS["max_slew_m"])
    _require(type(commands) is list and len(commands) == 2*microsteps, "incomplete bilateral batch")
    for i, cmd in enumerate(commands):
        _require(type(cmd) is dict and cmd.get("arm") == ("psm1", "psm3")[i % 2] and
                 cmd.get("accepted") is True, "invalid or refused bilateral microstep")
    return step
