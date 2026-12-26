"""Operator path. The planner only consumes keys and simulated encoders."""

from collections import deque
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from davinci_rcm.safety import Action, JawAction, SafetyDecision, control_context
from davinci_rcm.teleop.controls import axes
from davinci_rcm.teleop.schema import GOALS, ARMS
from . import shears
from .backend import CholeScorer
from .robot import Dock, HOME, FOV
from .capture import Recorder
from .records import NAMES
from .trace import dispatch


class Motion:
    def __init__(self, kit, fov=FOV):
        self.fov = fov
        self.dock = Dock(kit)
        self.kit = kit
        self.home = HOME[0].copy()
        self.pan_home = self.dock.initial[3][:2].copy()
        self.wrist = False
        self.stop()

    def stop(self):
        # No latent automatic motion on reconnect, resume or after a veto.
        self.returning = False
        self.remaining = 0
        self.follow = "fixed"
        self.goal = "off"
        self.drives = [deque() for _ in range(3)]
        self.rates = np.zeros((2, 3))

    def project(self, q, size):
        w, h = size
        cam = self.dock.fk(3, q[3])
        out = {}
        for i, a in enumerate(ARMS[:3]):
            x, y, z = cam.to_local(self.dock.fk(i, q[i]).tip)
            f = 0.5 * w / np.tan(np.deg2rad(0.5 * self.fov))
            if z > 0.0:
                out[a] = (w * 0.5 + x * f / z, h * 0.5 + y * f / z)
        return out

    def plan(self, cmd, obs):
        d = self.dock
        q, jaw = d.decode(obs.joint_positions)
        keys = cmd.held
        fine = "shift" in keys

        def drive(i, target):
            curve = shears.stroke if i == 1 else shears.ramp
            self.drives[i] = deque(curve(jaw[i], target))

        def toggle(i, shut, wide):
            pending = self.drives[i]
            last = pending[-1] if pending else jaw[i]
            drive(i, wide if last <= (shut + wide) * 0.5 else shut)

        left_step = fine and bool({"f", "g"}.intersection(cmd.events))
        right_step = fine and bool({"1", "3"}.intersection(cmd.events))
        for key in cmd.events:
            if key == "tab":
                self.wrist = not self.wrist
            if key in ("0", "1", "2", "3"):
                self.goal = GOALS[int(key)]
                self.remaining = 32 if key == "2" else 0
                self.drives[2].clear()
                if key != "0":
                    drive(2, 0.58 if self.goal == "release" else 0.058)
            if key in ("4", "5", "6"):
                self.follow = {"4": "hands", "5": "cut", "6": "home"}[key]
            if key == "g" and not fine:
                self.returning = not self.returning
        if left_step:
            self.returning = False
        if right_step:
            self.remaining = 0
            self.goal = "off"
            self.drives[2].clear()
        vector = np.zeros(len(NAMES))
        vector[-1] = GOALS.index(self.goal)
        out = []
        cam = d.fk(3, q[3])
        gain = 0.25 if "shift" in keys else 1.0

        def grip(i, value):
            vector[7 * i + 6] = value - jaw[i]
            out.append(JawAction(ARMS[i], float(value)))

        def trim(i, close, open_):
            direction = int(open_ in cmd.events) - int(close in cmd.events)
            self.drives[i].clear()
            if direction:
                # Fine adjustments operate on commanded aperture, never on
                # simulated damage, tissue coordinates or estimated pressure.
                step = 0.01 if jaw[i] < 0.12 else 0.04
                grip(i, float(np.clip(jaw[i] + direction * step, 0.0, 0.58)))

        def move(i, delta):
            vector[7 * i : 7 * i + 3] = delta * 0.001
            target = d.enc_action(i, q[i], delta)
            if target is None:
                self.returning = False
                return False
            out.append(Action(ARMS[i], target))
            return True

        blocked = False
        for i in (0, 1):
            v = axes(keys, ("ad", "sw", "qe") if i == 0 else ("jl", "ki", "uo"))
            if i == 0 and left_step:
                trim(0, "f", "g")
                self.rates[i] = 0
                continue
            if i == 0 and "f" in cmd.events:
                toggle(0, 0.058, 0.58)
                self.returning = False
            if i == 1 and self.kit == "scissors" and "h" in cmd.events:
                toggle(1, 0.0, shears.OPEN)
            # Ease the onset of a keypress, stop on release with no drift.
            if "tab" in cmd.events or self.rates[i] @ v <= 0:
                self.rates[i] = 0
            speed = min(1.0, np.linalg.norm(self.rates[i]) + 0.25)
            self.rates[i] = v = v * speed
            if np.any(v) or (i == 0 and (keys & {"r", "t"})):
                if i == 0:
                    self.returning = False
                if self.wrist and v.any():
                    inc = v[[2, 1, 0]] * gain * np.deg2rad(0.38 if i == 0 else 1.3)
                    target = d.pivot_action(i, q[i], inc)
                    if target is None:
                        blocked = True
                    else:
                        vector[7 * i + 3 : 7 * i + 6] = inc
                        out.append(Action(ARMS[i], target))
                else:
                    if i == 0 and keys & {"r", "t"}:
                        delta = np.array([-0.046, 0.075, 0.062]) * (int("r" in keys) - int("t" in keys))
                    else:
                        delta = (
                            cam.basis @ (v * [1, -1, 1]) * (0.109 if i == 0 and jaw[0] <= 0.105 else 0.32)
                        )
                    if not move(i, gain * delta):
                        blocked = True
            elif i == 0 and self.returning:
                delta = self.home - d.fk(0, q[0]).tip
                length = np.linalg.norm(delta)
                if length < 0.05 or jaw[0] <= 0.105:
                    self.returning = False
                else:
                    blocked |= not move(0, delta * min(1.0, 0.32 / length))
        if right_step:
            trim(2, "1", "3")
        elif self.remaining > 0 and not self.drives[2] and jaw[2] <= 0.105:
            self.remaining -= 1
            blocked |= not move(2, np.array([0.015, 0.035, 0.05625]))
        if not blocked:
            for i, drive_samples in enumerate(self.drives):
                if drive_samples:
                    grip(i, drive_samples.popleft())
            if self.kit == "hook" and "h" in cmd.events:
                out.append(JawAction("psm2", 0.0))
                vector[-2] = 1
        pan = axes(keys, (("left", "right"), ("up", "down")))
        if pan.any():
            self.follow = "fixed"
        elif self.follow == "home":
            pan = np.clip((self.pan_home - q[3][:2]) / 0.19, -1, 1)
            if np.linalg.norm(pan) < 0.02:
                self.follow = "fixed"
        elif self.follow in ("hands", "cut"):
            aim = d.fk(1, q[1]).tip
            if self.follow == "hands":
                aim = (aim + d.fk(0, q[0]).tip) * 0.5
            rel = cam.to_local(aim)
            if np.linalg.norm(rel[:2]) > 1.1:
                pan = np.clip(rel[:2] * 0.34, -1, 1)
        if pan.any():
            target = q[3].copy()
            target[:2] = np.clip(q[3][:2] + pan * 0.19, -6, 6)
            vector[21:23] = target[:2] - q[3][:2]
            out.append(Action("ecm", tuple(target)))
        return out, vector, blocked


class Console:
    def __init__(self, backend, record=None, depth=True):
        self.backend = backend
        self.root = Path(record) if record else Path("recordings")
        self.recording = bool(record)
        self.depth = depth
        self.saved = []
        self.recorder = None
        self.reset()

    def close(self):
        if self.recorder:
            path = self.recorder.close()
            if path:
                print(f"Saved {path}", flush=True)
                self.saved.append(path)

    def reset(self):
        self.close()
        self.obs = self.backend.reset()
        self.motion = Motion(self.backend.settings.kit, self.backend.settings.fov_deg)
        with control_context():
            q, _ = self.motion.dock.decode(self.obs.joint_positions)
            self.motion.home = self.motion.dock.fk(0, q[0]).tip
            self.motion.pan_home = q[3][:2].copy()
        self.scorer = CholeScorer(self.backend)
        self.score = self.scorer.score()
        self.recorder = Recorder(self.root, self.backend, depth=self.depth)
        self.recorder.recording = self.recording
        self.last = SafetyDecision(True, "ready", "ok")
        self.fault = False
        self.applied = [False] * 4
        self.history = []
        self.events = []

    def tick(self, cmd):
        if cmd.reset:
            self.reset()
            return
        if "f9" in cmd.events:
            self.recording = self.recorder.toggle()
        if self.fault or cmd.paused:
            self.motion.stop()
            self.recorder.break_segment()
            return
        before = self.obs
        now = perf_counter()
        with control_context():
            cmds, vector, blocked = self.motion.plan(cmd, before)
        self.last, self.applied = dispatch(self.backend, cmds)
        if blocked and self.last.allowed:
            self.last = SafetyDecision(False, "IK outside virtual workspace", "unreachable")
        if not self.last.allowed:
            self.motion.stop()
        self.fault = self.backend.reset_required
        self.obs = self.backend.observe()
        # Cancel a blocked jaw stroke. Continuing the old setpoints would
        # demand a discontinuous jump from the actual encoder angle.
        with control_context():
            _, jaw = self.motion.dock.decode(self.obs.joint_positions)
            for a in cmds:
                if isinstance(a, JawAction) and a.arm == "psm2" and abs(jaw[1] - a.opening_rad) > 1e-6:
                    self.motion.drives[1].clear()
        self.score = s = self.scorer.score()
        self.history = (self.history + [float(s["median_strain"])])[-60:]
        if cmds or not self.last.allowed:
            self.events = (
                self.events
                + [
                    dict(
                        step=s["tick"],
                        arms=list(dict.fromkeys(a.arm for a in cmds)),
                        code=self.last.code,
                        reason=self.last.reason,
                        allowed=self.last.allowed,
                        rolled_back=self.last.rolled_back,
                    )
                ]
            )[-8:]
        self.recorder.append(before, vector, self.last, s, self.applied, now)

    def display(self):
        s, m = self.score, self.motion
        with control_context():
            q, jaw = m.dock.decode(self.obs.joint_positions)
            marks = m.project(q, self.backend.settings.size)
        arms = []
        for i, a in enumerate(ARMS):
            lo, hi = m.dock.limits[i][2]
            fixed = i == 3 or (i == 1 and m.kit == "hook")
            arms.append(
                dict(
                    arm=a,
                    model="RGB-D" if i == 3 else "420" + m.dock.codes[i],
                    depth_mm=q[i][2] * 1000,
                    depth_ratio=(q[i][2] - lo) / (hi - lo),
                    jaw_ratio=None if fixed else jaw[i] / m.dock.rig.jaw_limit(a),
                    jaw_deg=None if fixed else np.rad2deg(jaw[i]),
                    committed=self.applied[i],
                )
            )
        label = ", ".join(s["critical_structure_injury"])
        card = SimpleNamespace(
            cut_mm=31 * s["dissection_ratio"],
            target_mm=31.0,
            torn=s["torn"],
            verified_done=s["verified_done"],
            median_strain=s["median_strain"],
            safety_vetoes=s["safety_vetoes"],
            failure_reason=label or None,
        )
        return dict(
            rgb=self.obs.rgb,
            marks=marks,
            recording=self.recording,
            steps=self.recorder.steps,
            wrist=m.wrist,
            goal=m.goal,
            follow=m.follow,
            decision=self.last.code,
            decision_reason=label or self.last.reason,
            decision_allowed=self.last.allowed,
            decision_rolled_back=self.last.rolled_back,
            veto_count=s["safety_vetoes"],
            score=card,
            arms=arms,
            events=self.events.copy(),
            strain_history=self.history.copy(),
            fault=self.fault,
            saved=self.saved[-1] if self.saved else None,
            chole={"advisories": self.backend.advisories} | {
                k: s[k]
                for k in (
                    "cut",
                    "total",
                    "dissection_ratio",
                    "liver_bleed_events",
                    "gallbladder_perforations",
                    "critical_structure_injury",
                    "slip_events",
                    "exposed_fraction",
                    "contact_stops",
                    "released",
                    "verified_done",
                    "heat_ticks",
                    "tick",
                    "contacts",
                    "bed_indent_mm",
                    "wall_samples",
                    "surface_indent_mm",
                    "leaf_hits",
                    "pole_depth_mm",
                    "jaw_bulge_mm",
                    "tooth_shear_mm",
                    "cavity_volume_mm3",
                    "cavity_target_mm3",
                    "wall_volume_mm3",
                    "rim_depth_mm",
                    "bridge_length_mm",
                    "aperture_mm2",
                    "pressure_ratio",
                    "reservoir_mm3",
                    "discharge_mm3_s",
                    "crosslink_failures",
                    "bridge_count",
                    "yielded",
                    "film_mm3",
                    "wall_film_mm3",
                    "removed_faces",
                    "plate_exposure",
                    "focus_mm",
                    "bubbles",
                    "thermal_peak",
                    "bed_conversion",
                    "wall_conversion",
                )
            },
        )
