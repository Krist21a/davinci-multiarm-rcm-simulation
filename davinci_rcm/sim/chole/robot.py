"""Virtual local docking. Same logical joint limits as the isolated Rig.
No IK of the proximal hardware is inferred. Forward kinematics are in mm here.
"""

from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
import hashlib
import json
import numpy as np
from scipy.optimize import lsq_linear
from davinci_rcm.kinematics import ARMS, Rig, shaft_pose, rcm_error
from davinci_rcm.paths import Assets
from . import resource
from .distal import models, rotation
from .mesh import unit
from . import shears

KITS = {"hook": ("049", "183", "093"), "scissors": ("172", "179", "093")}
WRIST = {"049": "0091", "183": "0093", "093": "0107", "172": "0107", "179": "0091"}
TCP = {
    "049": (0.0, 21.0, 0.0),
    "093": (0.0, 28.7, 0.0),
    "172": (0.03, 21.05, -1.45),
    "179": (0.04, 13.05, 1.59),
    "183": (1.34, 15.83, 0.87),
}
# Endpoints selected on the two tapered ends of the visual template.
HOME = np.array([[-23.35, 4.1, 7.42], [3.75, -7.0, 1.0], [30.16, 16.14, 11.32], [-14.0, -42.0, 140.0]])
OUT = np.array([[-0.96, 0.24, 0.47], [0.38, -0.79, 0.54], [1.0, 0.14, 0.42], [-0.11, -0.31, 0.98]])
QINS = (0.040, 0.026, 0.040, 0.080)
FOV = 44.0
PACK_SHA = "7438fc2764191b9c869290160be7a0bb58cbcd423e72103eee96165f10cbb283"


def profile(rig, kit):
    # Bind the exact kit to this new, private Rig before SimBackend creates
    # its standard SafetyShield. Do not touch shared descriptors or change M0.
    if kit == "hook":
        tools = dict(rig.tools)
        arms = dict(rig.roles["arms"])
        for arm, code, source in [("psm1", "049", "420172"), ("psm2", "183", "420179")]:
            model = "420" + code
            kin = dict(tools[source]["kinematics"])
            kin.update(
                pitch_to_yaw_m=float(WRIST[code]) / 1e4, jaw_limits_rad=(0.0, 1.0 if code == "049" else 0.0)
            )
            caps = ("grasp_tissue", "retract_tissue") if code == "049" else ("cut", "simulated_pulse")
            tools[model] = dict(model=model, capabilities=caps, kinematics=kin)
            arms[arm] = dict(arms[arm], instrument=model)
        rig.roles = MappingProxyType(dict(rig.roles, arms=MappingProxyType(arms)))
        rig.tools = MappingProxyType(tools)
    # Length is the integral of safely separated fibre columns across the bed.
    rig.task = MappingProxyType(dict(rig.task, cut=dict(rig.task["cut"], length_m=0.031)))
    return rig


@lru_cache(maxsize=2)
def identify(kit):
    # The pack digest binds every OBJ's geometry, units, link and leaf index.
    # Validate the actual neutral tips in addition to the manifest's model IDs.
    if hashlib.sha256(resource("visuals.npz").read_bytes()).hexdigest() != PACK_SHA:
        raise ValueError("Unexpected geometry")
    result = []
    archive = models()
    for code in KITS[kit]:
        names = ["tip_183"] if code == "183" else ["tip_" + code + "_" + str(k) for k in (1, 2)]
        for key in [*names, "wrist_pitch_" + WRIST[code], "wrist_yaw_" + WRIST[code]]:
            part = archive[key]
            if not np.isfinite(part).all() or len(archive[key + "_faces"]) < 20:
                raise ValueError("Missing instrument surface")
        reach = max(archive[n][:, 1].max() for n in names) + (7.7 if code == "093" else 0)
        if abs(reach - TCP[code][1]) > 0.32:
            raise ValueError("Unexpected tip reference")
        result.append("420" + code)
    return tuple(result)


@dataclass
class Pose:
    tip: np.ndarray
    basis: np.ndarray  # columns for jaw opening, distal direction, lateral
    yaw: np.ndarray
    pitch: np.ndarray
    pitch_axes: np.ndarray
    shaft: np.ndarray
    port: np.ndarray

    def to_local(self, p):
        return (p - self.tip) @ self.basis


def frame(approach, i):
    z = -unit(approach)
    side = np.array([0.0, 1.0, -0.37 if i == 0 else 0.46]) if i in (0, 2) else np.array([1.0, 0.0, 0.0])
    y = unit(np.cross(z, side))
    return np.column_stack([np.cross(y, z), y, z])


def rx(a):
    s, c = np.sin(a), np.cos(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


class Dock:
    def __init__(self, kit, rig=None):
        self.rig = profile(Rig(Assets()), kit) if rig is None else rig
        self.kit = kit
        self.codes = KITS[kit]
        self.q0 = [np.array([0.0, 0.0, d, 0.0, 0.0, 0.0]) for d in QINS[:3]] + [np.array([0.0, 0.0, 0.08])]
        self.limits = [np.array(self.rig.limits(a)) for a in ARMS]
        self.tcp = [np.array(TCP[c]) for c in self.codes]
        self.wrist = [float(WRIST[c]) * 0.1 for c in self.codes]
        self.config = []
        self.centres = []
        self.ports = []
        for i, a in enumerate(ARMS):
            cfg = self.rig.arms[a]
            r = frame(OUT[i], i)
            pivot = HOME[i].copy()
            if i < 3:
                pivot -= r[:, [0, 2, 1]] @ (self.tcp[i] * [1, 1, -1])
                pivot -= r[:, 2] * self.wrist[i]
            d = 1000 * (cfg["rcm_distance_home"] + cfg["insertion_home"] - QINS[i])
            # Take the calibrated 430.1 mm shaft-to-pitch offset from M0.
            length = 0.0 if i == 3 else 430.1
            port = pivot + (d - length) * r[:, 2]
            cfg = dict(
                cfg, rcm_world=port * 0.001, axis_home=r[:, 2], transverse_x=r[:, 0], transverse_y=r[:, 1]
            )
            self.ports.append(port)
            self.config.append(cfg)
            self.centres.append(r)
        self.default_jaws = [0.058, 0.0 if kit == "hook" else shears.OPEN, 0.058]
        self.initial = [q.copy() for q in self.q0]
        if kit == "scissors":
            # Leave room on both sides of the shaft-yaw stop for TCP pivots.
            self.initial[1][5] = 0.24
        self.initial[1] = self.solve(1, self.initial[1], np.array([-8.0, -9.0, 2.4]))
        self.cam_align = self.centres[3].T @ frame(HOME[3] - [1.0, 1.0, 2.0], 3)
        self.home_enc = json.loads(resource("encoders.json").read_text(encoding="utf8"))
        self.enc = np.array([self.home_enc[n] for n in self.rig.encoders], float)
        self.start = np.cumsum([0] + [len(self.config[i]["joints"]) + 6 for i in range(3)])
        self.slices = [j + len(r["joints"]) for j, r in zip(self.start, self.config)]
        assert self.slices[-1] == 47

    def fk(self, i, q):
        m = shaft_pose(self.config[i], q[:3])
        r = m[:3, :3]
        port = self.ports[i]
        if i == 3:
            pos = 1000 * m[:3, 3]
            return Pose(pos, r @ self.cam_align, pos, pos, r, r, port)
        pitch = 1000 * m[:3, 3] + 430.1 * r[:, 2]
        rolled = r @ rotation(q[3])
        p = rolled[:, [0, 2, 1]] * np.array([1, 1, -1]) @ rx(q[4])
        yaw = pitch + self.wrist[i] * p[:, 1]
        basis = p @ rotation(q[5])
        return Pose(yaw + basis @ self.tcp[i], basis, yaw, pitch, p, r, port)

    def drift(self, i, pose):
        return rcm_error(pose.port * 0.001, pose.pitch * 0.001, pose.shaft[:, 2])

    def camera(self, q):
        from .camera import Camera

        p = self.fk(3, q)
        z = -p.basis[:, 2]
        x = unit(np.cross([0, 1, 0], z))
        roll = np.degrees(np.arctan2(-np.dot(np.cross(z, x), p.basis[:, 0]), x @ p.basis[:, 0]))
        return Camera(tuple(p.tip), tuple(p.tip - 145 * z), FOV, distortion=0.0, roll_deg=float(roll))

    def encoders(self, q, jaw):
        # Synthetic convention of the repo's offline engine. First two setup
        # channels encode logical shaft angles, the rest stay at the M0 setup.
        enc = self.enc.copy()
        for i, p in enumerate(q):
            j, k = self.start[i], self.slices[i]
            enc[j : j + 2] = np.deg2rad(p[:2])
            enc[k : k + len(p) - 2] = p[2:]
            if i != 3:
                enc[k + 4 : k + 6] = jaw[i] * 0.5
        return enc

    def decode(self, enc):
        return (
            [
                np.r_[np.rad2deg(enc[j : j + 2]), enc[k : k + (4 if i < 3 else 1)]]
                for i, (j, k) in enumerate(zip(self.start, self.slices))
            ],
            [float(enc[k + 4] + enc[k + 5]) for k in self.slices[:3]],
        )

    def shaft_jacobian(self, i, q, p):
        jac = np.empty((3, 3))
        for j in (0, 1):
            diff = 0.0002 if q[j] + 0.0002 <= self.limits[i][j, 1] else -0.0002
            trial = q.copy()
            trial[j] += diff
            jac[:, j] = (self.fk(i, trial).tip - p.tip) / diff
        jac[:, 2] = 1000.0 * p.shaft[:, 2]
        return jac

    def pivot_action(self, i, seed, inc):
        """Compensate wrist articulation about the nominal closed tool tip."""
        target = self.fk(i, seed).tip
        lo, hi = self.limits[i].T
        q = seed.copy()
        q[3:] += inc
        if np.any(q < lo) or np.any(q > hi):
            return None
        for _ in range(4):
            p = self.fk(i, q)
            err = target - p.tip
            if err @ err < 1e-10:
                return tuple(map(float, q))
            q[:3] += np.linalg.solve(self.shaft_jacobian(i, q, p), err)
            if np.any(q < lo) or np.any(q > hi):
                return None
        return None

    def solve(self, i, seed, goal, steps=9):
        # Damped, bounded differential IK. Recheck the actual target error.
        q = seed.copy()
        lo, hi = self.limits[i].T
        scale = np.array([1.0, 1.0, 0.002, 0.019, 0.077, 0.077])
        for _ in range(steps):
            p = self.fk(i, q)
            err = goal - p.tip
            if err @ err < 1.0e-7:
                break
            jac = np.empty((3, 6))
            jac[:, :3] = self.shaft_jacobian(i, q, p)
            jac[:, 3:] = np.cross(
                [p.shaft[:, 2], p.pitch_axes[:, 0], p.basis[:, 2]],
                [p.tip - p.pitch, p.tip - p.pitch, p.tip - p.yaw],
            ).T
            M = jac * scale
            v = M.T @ np.linalg.solve(M @ M.T + np.eye(3) * 0.0005, err)
            if np.any(q + v * scale < lo) or np.any(q + v * scale > hi):
                v = lsq_linear(
                    np.vstack([M, 0.021 * np.eye(6)]),
                    np.r_[err, np.zeros(6)],
                    bounds=((lo - q) / scale, (hi - q) / scale),
                    method="bvls",
                ).x
            q = np.clip(q + scale * v, lo, hi)
        return q

    def enc_action(self, i, q, delta):
        desired = self.fk(i, q).tip + delta
        dst = self.solve(i, q, desired, 3)
        if np.linalg.norm(self.fk(i, dst).tip - desired) > 0.055:
            return None
        return tuple(map(float, dst))


def capsule_gap(pairs):
    # Segment/segment closest approach, including the four boundary solutions.
    a, b, c, d, rad = pairs
    u, v, e = b - a, d - c, a - c

    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    uu, uv, vv = dot(u, u), dot(u, v), dot(v, v)
    ue, ve = dot(u, e), dot(v, e)
    s = np.clip((uv * ve - vv * ue) / np.maximum(uu * vv - uv * uv, 1.0e-12), 0, 1)
    t = np.clip((ve + uv * s) / np.maximum(vv, 1e-12), 0, 1)
    s = np.clip((uv * t - ue) / np.maximum(uu, 1e-12), 0, 1)
    return np.linalg.norm(e + s[:, None] * u - t[:, None] * v, axis=1) - rad


# The third segment is split into two leaf capsules on open tools.
def capsules(poses, jaws, codes):
    parts = []
    for i, p in enumerate(poses):
        if i == 3:
            parts.append([(p.port, p.tip, 5.8)])
            continue
        c = codes[i]
        group = [(p.port, p.pitch, 4.0), (p.pitch, p.yaw, 4.42 if c == "179" else 3.95)]
        if c == "183":
            group.extend(
                [(p.yaw, p.yaw + p.basis[:, 1] * 8.0, 2.82), (p.yaw + p.basis[:, 1] * 8.0, p.tip, 2.1)]
            )
        elif c == "179":
            group.append((p.yaw, p.yaw + p.basis @ shears.PIN, 2.95))
            group.extend((a, b, max(r, 1.43)) for a, b, r in shears.segments(p, jaws[i]))
        else:
            pivot = 7.7 - 2.100845 * jaws[i] if c == "093" else 0.0
            pivot_pt = p.yaw + p.basis[:, 1] * pivot
            if pivot > 0:
                group.append((p.yaw, pivot_pt, 2.33))
            for s in (-1, 1):
                local = np.array(TCP[c]) - np.array([0.0, 7.7 if c == "093" else pivot, 0.0])
                tip = pivot_pt + p.basis @ rotation(s * jaws[i] / 2) @ local
                group.append((pivot_pt, tip, 2.5))
        parts.append(group)
    return parts


def clearance(parts):
    pairs = [
        (a, b, c, d, r + s)
        for i, group in enumerate(parts)
        for a, b, r in group
        for other in parts[:i]
        for c, d, s in other
    ]
    return float(capsule_gap(tuple(map(np.asarray, zip(*pairs)))).min())
