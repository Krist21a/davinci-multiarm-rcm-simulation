"""Action-driven optical fixture. No physics, historical replay or live RPC."""

from dataclasses import dataclass, replace

import numpy as np

from ..safety import JawAction
from ..tissue.pbd import H, NV, centre_band, constraint_table
from .backend import SensorObservation, SimBackend
from .fake import FakeSignals, _FakeEngine

SCENARIOS = (
    "nominal", "occlusion_transient", "occlusion_persistent", "slip_regrasp",
    "slip_handover", "relax", "relax_large", "handover_tension",
)


class OfflineBackend(SimBackend):
    """A marked synthetic coupon on an insertion rail. Faults belong to the plant."""

    metres_per_pixel = 0.00025

    def __init__(self, scenario="nominal", *, root=None):
        if scenario not in SCENARIOS:
            raise ValueError("Unknown offline scenario")
        super().__init__(lambda assets, rig: _Coupon(rig, scenario), root=root)


@dataclass
class _Sheet:
    dye_m: float = 0.0
    broken: frozenset = frozenset()
    bites: int = 0
    hidden_since: int | None = None
    slack_m: float = 0.0


class _Coupon(_FakeEngine):
    """Dye on the blade and damage to the spring grid are separate measurements."""

    def __init__(self, rig, scenario):
        super().__init__(rig, FakeSignals(contacts=(0, 0)), None)
        self.scenario = scenario
        self.sheet = _Sheet()

    def open(self):
        super().open()
        self.q["psm2_joint7"] = .031  # parked, 3 mm before guide origin
        for arm in ("psm1", "psm3"):
            for joint in self.rig.arms[arm]["grip_joints"]:
                self.q[joint] = .25

    def observe(self):
        rgb = np.zeros((40, 96, 3), np.uint8)
        depth = np.full(rgb.shape[:2], .10, np.float32)
        s = self.sheet
        hidden = s.hidden_since is not None and (
            self.scenario == "occlusion_persistent" or self.ticks - s.hidden_since <= 3)
        if not hidden:
            pitch = OfflineBackend.metres_per_pixel
            tip = round((self.q["psm2_joint7"] - .034) / pitch)
            end = round(s.dye_m / pitch)
            # Synthetic rail and jaws for human review. All colours stay below
            # the fiducial threshold. Only encoders and visible dye drive the image.
            rgb[:] = (12, 27, 39)
            rgb[6:35, 17:83] = (91, 68, 81)
            rgb[7:34, 18:82] = (121, 83, 91)
            rgb[9:33:4, 18:82] = (132, 94, 101)
            rgb[7:34, 20:82:4] = (132, 94, 101)
            rgb[20, 20:57:2] = (179, 161, 134)
            for arm, y, side in (("psm1", 8, -1), ("psm3", 32, 1)):
                gap = int(self.q[arm + "_joint10"] * 10)
                x = 48 + round((self.q[arm + "_joint7"] - .04) / pitch)
                if 3 <= x < 93:
                    rgb[min(y, y+side*7):max(y, y+side*7), x-2:x+2] = (91, 150, 152)
                    for offset in (-gap, gap):
                        rgb[y-1:y+2, x+offset-1:x+offset+1] = (164, 193, 186)
            blade = 20 + tip
            rgb[16:19, :max(0, blade-6)] = (79, 116, 150)
            for j in range(7):
                if 0 <= blade-j < 96:
                    spread = round(self.q["psm2_joint10"] * (6-j))
                    rgb[17-spread, blade-j] = rgb[17+spread, blade-j] = (184, 197, 199)
            rgb[20, 20] = (0, 255, 255)
            rgb[20, 56] = (255, 255, 0)
            if 0 <= 20 + tip < rgb.shape[1]:
                rgb[17, 20 + tip] = (0, 0, 255)
            # Closed blades obscure the fresh dye until the cutter backs off.
            if self.q["psm2_joint10"] or tip < end:
                rgb[23, 20:21 + end] = (255, 0, 255)
        return SensorObservation(rgb, depth, np.array(list(self.q.values()), np.float64))

    def score_structure(self):
        return dict(constraints=constraint_table(self.sheet.broken), torn=self.signals.torn,
                    median_strain=self.signals.median_strain)

    def begin(self, action):
        if not super().begin(action):
            return False
        self.saved = replace(self.sheet)
        return True

    def rollback(self):
        self.sheet = self.saved
        return super().rollback()

    def _slacken(self, metres):
        self.sheet.slack_m = metres
        self.signals = replace(self.signals, median_strain=.01)

    def _bite(self):
        s = self.sheet
        distance = self.q["psm2_joint7"] - .034
        if distance <= s.dye_m + 1e-9:
            return
        # The blade spans only one advance. A leap can leave an uncut gap.
        span = self.rig.task["cut"]["advance_m"]
        start, stop = max(0, round((distance - span) / H)), round(distance / H)
        s.broken |= frozenset(edge for j in range(start, min(stop, NV - 1))
                              for edge in centre_band(j))
        s.dye_m = distance
        s.bites += 1
        self.signals = replace(self.signals, cut_m=round(stop * H, 9))
        if s.bites == 1:
            if self.scenario in ("relax", "relax_large"):
                self._slacken(.0015 if self.scenario == "relax_large"
                              else self.rig.task["events"]["relax_m"])

    def _grip(self, arm):
        handover = self.scenario in ("slip_handover", "handover_tension")
        contacts = list(self.signals.contacts)
        yaw = self.q[self.rig.arms[arm]["joints"][0]["name"]]
        if handover and self.sheet.bites:
            # PSM1 cannot reseat on its original side. Require an actual exchange.
            success = yaw > .01 if arm == "psm1" else yaw < -.01
        else:
            success = True
        contacts[0 if arm == "psm1" else 1] = 4 if success else 0
        self.signals = replace(self.signals, contacts=tuple(contacts))
        if self.scenario == "handover_tension" and self.sheet.bites and min(contacts) == 4:
            self._slacken(self.rig.task["events"]["relax_m"])

    def write(self, action):
        arm = action.arm
        prev = self.q[self.rig.arms[arm]["insertion_joint"]]
        opened = self.q["psm2_joint10"] > 0
        super().write(action)
        s = self.sheet
        if isinstance(action, JawAction):
            if arm == "psm2" and opened and action.opening_rad == 0:
                self._bite()
            elif arm != "psm2" and action.opening_rad == 0:
                self._grip(arm)
        elif arm == "ecm":
            if action.target[0] != 0:
                s.hidden_since = None
        elif arm == "psm2":
            if (not s.bites and s.hidden_since is None and action.target[2] > .034
                    and self.scenario.startswith("occlusion_")):
                s.hidden_since = self.ticks
            if s.bites == 1 and prev > .034001 and action.target[2] <= .034001:
                # Slip starts on the first back-off. A further loss below the hard floor
                # during a protected tick would latch the Step 2 interlock.
                minimum = self.rig.task["grasp"]["min_nodes"]
                if self.scenario == "slip_regrasp":
                    self.signals = replace(self.signals, contacts=(minimum, 4))
                if self.scenario in ("slip_handover", "handover_tension"):
                    self.signals = replace(self.signals, contacts=(minimum, minimum))
        elif s.slack_m:
            gained = max(0., prev - action.target[2])
            s.slack_m = max(0., s.slack_m - gained / 2)
            if s.slack_m < 1e-10:
                self.signals = replace(self.signals, median_strain=.08)
        return True
