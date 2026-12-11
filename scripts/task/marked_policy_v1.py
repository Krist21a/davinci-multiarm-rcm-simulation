"""Trusted optical-cue policy interface for the registered marked fixed arm."""
from enum import Enum
from typing import Protocol


class Cue(Enum):
    TRACKING = 'tracking'
    REQUIRED_VIEW = 'required_view'
    SUPPORT_DEFICIT = 'support_deficit'


class Action(Enum):
    HOLD = 'hold'
    REQUEST_GUARDED = 'request_guarded'


class CoordinationPolicy(Protocol):
    def decide(self, cue: Cue) -> Action: ...


class FixedPolicy:
    def decide(self, cue: Cue) -> Action:
        if not isinstance(cue, Cue):
            raise ValueError('unrecognized optical cue')
        return Action.HOLD
