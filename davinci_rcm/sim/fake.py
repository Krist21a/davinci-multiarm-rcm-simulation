"""Deterministic offline fixture. No physics or qualification is implied."""

from dataclasses import dataclass, replace

import numpy as np

from ..kinematics import ARMS
from ..safety import JawAction
from ..safety.shield import Readings
from ..tissue.pbd import H, NV, centre_band, constraint_table
from .backend import SensorObservation, SimBackend


@dataclass(frozen=True, slots=True)
class FakeSignals:
    """Trusted test fixture inputs. These are never part of the observation."""

    collision_free: bool = True
    joints_ok: bool = True
    drift_m: tuple = (0.0,) * 4
    identified: tuple = ("420172", "420179", "420093", "endoscope_camera")
    contacts: tuple = (4, 4)
    torn: int = 0
    cut_m: float = 0.0
    median_strain: float = 0.08


class FakeBackend(SimBackend):
    def __init__(self, *, root=None, initial=FakeSignals(), after_write=None):
        super().__init__(lambda assets, rig: _FakeEngine(rig, initial, after_write), root=root)


class _FakeEngine:
    def __init__(self, rig, initial, after_write):
        self.rig, self.signals, self.after = rig, initial, after_write

    def open(self):
        self.ticks = 0
        self.q = dict.fromkeys(self.rig.encoders, 0.0)
        for c in self.rig.arms.values():
            self.q[c["insertion_joint"]] = c["insertion_home"]
        self.checkpoint = None

    def observe(self):
        # The first channel is an offline clock pattern, independent of structural state.
        rgb = np.zeros((12, 16, 3), np.uint8)
        rgb[..., 0] = self.ticks % 256
        return SensorObservation(rgb, np.ones((12, 16), np.float32),
                                 np.array(list(self.q.values()), dtype=np.float64))

    def readings(self):
        s = self.signals
        return Readings(s.joints_ok, s.collision_free, s.drift_m, s.identified)

    def structure(self):
        s = self.signals
        return dict(torn=s.torn, cut_m=s.cut_m, median_strain=s.median_strain,
                    grasped=dict(zip(("psm1", "psm3"), s.contacts, strict=True)))

    def score_structure(self):
        # An explicitly supplied fake length represents complete centre rows only.
        rows = round(self.signals.cut_m / H)
        if not 0 <= rows < NV or abs(rows * H - self.signals.cut_m) > 1e-12:
            raise ValueError("Fixture requires an integral number of rows")
        broken = {edge for row in range(rows) for edge in centre_band(row)}
        return dict(constraints=constraint_table(broken), torn=self.signals.torn,
                    median_strain=self.signals.median_strain)

    def begin(self, action):
        if self.checkpoint is not None:
            return False
        self.checkpoint = self.q.copy(), self.signals
        return True

    def write(self, action):
        a, c = action.arm, self.rig.arms[action.arm]
        if isinstance(action, JawAction):
            changed = self.q[c["grip_joints"][0]] != action.opening_rad / 2
            if changed and a in ("psm1", "psm3"):
                contacts = list(self.signals.contacts)
                contacts[0 if a == "psm1" else 1] = 0
                self.signals = replace(self.signals, contacts=tuple(contacts))
            for name in c["grip_joints"]:
                self.q[name] = action.opening_rad / 2
        else:
            # Synthetic setup encoders represent the two shaft angles, not physical IK.
            for joint, angle in zip(c["joints"][:2], action.target[:2], strict=True):
                self.q[joint["name"]] = np.deg2rad(angle)
            self.q[c["insertion_joint"]] = action.target[2]
            if a in ARMS[:3]:
                for name, angle in zip(("_joint8", "_joint9", "_wrist_yaw_joint"), action.target[3:], strict=True):
                    self.q[a + name] = angle
        if self.after is not None:
            self.signals = self.after
        return True

    def rollback(self):
        self.q, self.signals = self.checkpoint
        self.checkpoint = None
        return True

    def commit(self):
        self.checkpoint = None
        return True

    def tick(self):
        self.ticks += 1

    def close(self):
        self.checkpoint = None
