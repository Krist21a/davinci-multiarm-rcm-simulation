"""Keyboard, assist objectives and camera-relative commands. No simulator needed."""
from dataclasses import dataclass
from threading import Lock

import numpy as np


# Key codes keep the two letter clusters independent of Shift/Caps Lock on Windows.
SPECIAL = {9: 'tab', 16: 'shift', 27: 'escape', 32: 'space', 116: 'f5', 120: 'f9',
           37: 'left', 38: 'up', 39: 'right', 40: 'down', 160: 'shift', 161: 'shift'}
CONTINUOUS = frozenset('qweasdrtuiojkl') | {'left', 'right', 'up', 'down'}
EVENTS = frozenset('fhcg0123456') | {'tab'}
ALL = CONTINUOUS | EVENTS | {'space', 'escape', 'f5', 'f9', 'shift'}


def key_name(code):
    return chr(code).lower() if 48 <= code <= 57 or 65 <= code <= 90 else SPECIAL.get(code)


@dataclass(frozen=True)
class Input:
    held: frozenset = frozenset()
    events: tuple = ()
    paused: bool = False
    reset: bool = False


class Keys:
    """One writer (Tk) and one reader (simulation). Coalesce taps, never queue motion."""
    def __init__(self):
        self.lock = Lock()
        self.down = set()
        self.ready = False
        self.reset = False
        self._pause()

    def _pause(self):
        self.paused = True
        self.active = set()
        self.taps = set()
        self.events = []

    def enable(self):
        with self.lock:
            self._pause()
            self.ready = True

    def blur(self):
        with self.lock:
            self.down.clear()
            self._pause()

    def press(self, key):
        with self.lock:
            if key not in ALL or key in self.down or not self.ready:
                return
            self.down.add(key)
            if key == 'escape' or (key == 'space' and not self.paused):
                self._pause()
            elif key == 'space':
                self.paused = False
            elif key == 'f5' and self.paused:
                self.ready, self.reset = False, True
            elif key == 'f9':
                self.events.append(key)
            elif not self.paused:
                if key in EVENTS:
                    if key in ('0', '1', '2', '3'):
                        self.events = [x for x in self.events if x not in ('0', '1', '2', '3')]
                    if key not in self.events:
                        self.events.append(key)
                else:
                    self.active.add(key)
                    self.taps.add(key)

    def release(self, key):
        with self.lock:
            self.active.discard(key)
            self.down.discard(key)

    def poll(self):
        with self.lock:
            frame = Input(frozenset(self.active | self.taps), tuple(self.events), self.paused, self.reset)
            self.taps.clear()
            self.events.clear()
            self.reset = False
            return frame


def axes(keys, pairs):
    delta = np.array([int(plus in keys) - int(minus in keys) for minus, plus in pairs], float)
    return delta / max(1., np.linalg.norm(delta))


def manual(keys, left, wrist, holding, camera, forward, outward):
    """Three command axes per hand. Return (translation in m, wrist delta in radians)."""
    v = axes(keys, ('ad', 'sw', 'qe') if left else ('jl', 'ki', 'uo'))
    gain = .25 if 'shift' in keys else 1.
    if wrist:
        # Logical wrist [roll, pitch, yaw]. Lower the gain where tissue is pinned.
        return np.zeros(3), v[[2, 1, 0]] * np.deg2rad(.25 if holding else 1.5) * gain
    if left and ('r' in keys or 't' in keys):
        return outward * (int('r' in keys) - int('t' in keys)) * .0001 * gain, np.zeros(3)
    # CoppeliaSim sensor local +x points screen-left. Tool advance follows the jaw axis.
    d = -camera[:, 0] * v[0] + camera[:, 1] * v[1] + forward * v[2]
    step = (.0001 if holding else .0004) * gain
    return step * d / max(1., np.linalg.norm(d)), np.zeros(3)


def camera_step(error, target, limits, focal):
    """Near-centre ECM local servo. Positive yaw/pitch move the projected point right/down."""
    err = np.asarray(error, float)
    if np.linalg.norm(err) < .006 * focal:
        return None
    change = np.clip(-np.rad2deg(err / focal) * .5, -.4, .4)
    dest = np.clip(np.asarray(target[:2]) + change, -limits, limits)
    if np.max(np.abs(dest - target[:2])) < .005:
        return None
    return [*dest, target[2]]


def assistance(goal, left, right, condition, remaining):
    """The live policy sees only finite-state support and tension advisories."""
    if condition not in ('ok', 'slip_psm1', 'slip_psm3', 'slip_both', 'low_tension'):
        return 'stop'
    if goal == 'release':
        return 'release' if right else 'retreat'
    if goal == 'off':
        return 'hold'
    if goal == 'auto' and not left:
        return 'wait'
    if not right:
        return 'approach'
    if goal == 'auto' and condition == 'low_tension':
        return 'pull' if remaining else 'budget'
    return 'hold'
