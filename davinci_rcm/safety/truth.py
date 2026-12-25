"""Purpose-scoped reads. The backend owns its source and never gives it to a policy."""

from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from types import MappingProxyType

import numpy as np

from ..kinematics.rcm import number


class TruthReadInControl(RuntimeError):
    """A caller attempted to cross the control/scoring boundary."""


class Veto(str, Enum):
    CLEAR = "clear"
    TEAR = "tear"
    OVERCUT = "overcut"
    STRAIN = "strain"
    WEAK = "weak_grasp"
    SLIP_PRIMARY = "slip_psm1"
    SLIP_ASSIST = "slip_psm3"
    SLIP_BOTH = "slip_both"
    SLACK = "low_tension"
    UNKNOWN = "missing_reading"


_scope = ContextVar("davinci_truth_scope", default=None)


@contextmanager
def control_context():
    """Prevent a policy callback from promoting itself to scorer or monitor."""
    token = _scope.set((None, "control"))
    try:
        yield
    finally:
        _scope.reset(token)


def require_independent_scoring():
    """Guard before checking episode state or returning any cached result."""
    if _scope.get() is not None:
        raise TruthReadInControl("Episode settlement requires an independent caller")


def _snapshot(value):
    """Detach numeric arrays as well as the nested JSON-like controller records."""
    if isinstance(value, np.ndarray):
        return _snapshot(value.tolist())
    if isinstance(value, dict):
        return MappingProxyType({key: _snapshot(v) for key, v in value.items()})
    # Offline constraint tables are flat tuples of immutable integer triples.
    # Never share a subclass or a container that might hold mutable members.
    if type(value) is tuple and all(type(item) is int for item in value):
        return value
    if isinstance(value, (list, tuple)):
        return tuple(map(_snapshot, value))
    if value is None or isinstance(value, (bool, str)) or number(value):
        return value
    raise ValueError("Unsupported structural sample")


class GroundTruth:
    """Construct only in the independent scorer or inside the trusted safety boundary."""

    def __init__(self, source, *, scorer_only=False):
        self.__scorer_only = scorer_only
        self.__source = source

    @contextmanager
    def purpose(self, name):
        current = _scope.get()
        if self.__scorer_only and name != "scorer":
            raise TruthReadInControl("This channel is restricted to independent scoring")
        if name not in ("scorer", "safety_monitor", "control", "policy"):
            raise TruthReadInControl("Unknown truth purpose")
        # A shield called from a policy may obtain a veto, never a scorer view.
        if current and current != (self, name) and name == "scorer":
            raise TruthReadInControl("Cannot elevate a nested truth scope")
        token = _scope.set((self, name))
        try:
            yield self
        finally:
            _scope.reset(token)

    def read(self):
        if _scope.get() != (self, "scorer"):
            raise TruthReadInControl("Structural data is restricted to the scorer")
        return _snapshot(self.__source())

    def monitor(self, *, minimum, maximum_m, max_strain, require_support, low_strain=None):
        """Expose only an enum, never raw coordinates, counts or exception text."""
        if _scope.get() != (self, "safety_monitor"):
            raise TruthReadInControl("Safety monitor purpose required")
        try:
            data = self.__source()
            torn, length, strain = data["torn"], data["cut_m"], data["median_strain"]
            counts = tuple(data["grasped"][arm] for arm in ("psm1", "psm3"))
            if (type(torn) is not int or torn < 0 or not number(length) or length < 0
                    or not number(strain) or strain < -1
                    or any(type(n) is not int or n < 0 for n in counts)):
                return Veto.UNKNOWN
            if torn:
                return Veto.TEAR
            if length > maximum_m:
                return Veto.OVERCUT
            if strain > max_strain:
                return Veto.STRAIN
            if require_support and min(counts) < minimum:
                return Veto.WEAK
            if low_strain is not None:
                # One contact of reserve for planned recovery. The hard minimum
                # during actuation remains unchanged, including across all ticks.
                left, right = (n <= minimum for n in counts)
                if left and right:
                    return Veto.SLIP_BOTH
                if left or right:
                    return Veto.SLIP_PRIMARY if left else Veto.SLIP_ASSIST
                if strain < low_strain:
                    return Veto.SLACK
            return Veto.CLEAR
        except Exception:
            return Veto.UNKNOWN
