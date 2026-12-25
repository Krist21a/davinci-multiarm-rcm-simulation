"""Software remote-center geometry. Shaft angles are degrees, lengths are metres."""

from math import isfinite
from numbers import Real
from types import MappingProxyType

import numpy as np
from scipy.spatial.transform import Rotation

ARMS = ("psm1", "psm2", "psm3", "ecm")


def number(x):
    return isinstance(x, Real) and not isinstance(x, bool) and isfinite(x)


def vector(value):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("Expected a finite 3-vector")
    return v


def unit(value):
    v = vector(value)
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Invalid axis")
    return v / norm


def rcm_error(pivot, origin, axis) -> float:
    """Distance from a fixed port to the infinite shaft line, independent of axis scale."""
    return float(np.linalg.norm(np.cross(vector(pivot) - vector(origin), unit(axis))))


def within_limits(q, limits) -> bool:
    """Check complete vectors, including both endpoints. Never truncate mismatched lists."""
    try:
        return len(q) == len(limits) > 0 and all(
            number(x) and number(lo) and number(hi) and lo <= x <= hi
            for x, (lo, hi) in zip(q, limits, strict=True)
        )
    except (TypeError, ValueError, OverflowError):
        return False


def shaft_limits(config):
    lim = config["limits"]
    return ((-lim["yaw_deg"], lim["yaw_deg"]), (-lim["pitch_deg"], lim["pitch_deg"]),
            (lim["insertion_min"], lim["insertion_max"]))


class Rig:
    """Verified four-arm configuration. Setup joints and logical tool axes are distinct."""

    def __init__(self, assets):
        configs = assets.config("instruments/rcm_config.json")
        if tuple(c["arm"] for c in configs) != ARMS:
            raise ValueError("Unexpected controller arm order")
        self.arms = MappingProxyType({c["arm"]: c for c in configs})
        self.roles = assets.config("instruments/roles.json")
        self.tools = MappingProxyType({
            m: assets.config(f"instruments/{m}.json")
            for m in ("420006", "420093", "420172", "420179", "legacy_lnd")
        })
        self.task = assets.config("task/cut_task.json")
        self.encoders = tuple(n for c in configs for n in encoder_names(c))

    def tool(self, arm):
        return self.tools[self.roles["arms"][arm]["instrument"]]

    def limits(self, arm):
        shaft = shaft_limits(self.arms[arm])
        if arm == "ecm":
            return shaft
        k = self.tool(arm)["kinematics"]
        return shaft + (k["roll_limits_rad"], k["wrist_pitch_limits_rad"], k["wrist_yaw_limits_rad"])

    def jaw_limit(self, arm):
        # ProGrasp's moving hinge law ends at a total opening of 60 degrees.
        tool = self.tool(arm)
        hi = tool["kinematics"]["jaw_limits_rad"][1]
        return min(hi, 1.0472) if tool["model"] == "420093" else hi


def encoder_names(config):
    arm = config["arm"]
    yield from (j["name"] for j in config["joints"])
    yield config["insertion_joint"]
    if arm != "ecm":
        yield from (arm + "_joint8", arm + "_joint9", arm + "_wrist_yaw_joint")
        yield from config["grip_joints"]


def shaft_pose(config, q):
    """Match control() in the Lua RCM controller, using minimal transport for free roll."""
    if not within_limits(q, shaft_limits(config)):
        raise ValueError("Shaft command outside limits")
    yaw, pitch = np.tan(np.deg2rad(q[:2]))
    home = unit(config["axis_home"])
    u, v = vector(config["transverse_x"]), vector(config["transverse_y"])
    axis = unit(home + yaw * u + pitch * v)
    cross = np.cross(home, axis)
    angle = np.arctan2(np.linalg.norm(cross), home @ axis)
    x = Rotation.from_rotvec(cross / np.sinc(angle / np.pi)).apply(u)
    y = unit(np.cross(axis, x))
    out = np.eye(4)
    out[:3, :3] = np.column_stack((np.cross(y, axis), y, axis))
    distance = config["rcm_distance_home"] - (q[2] - config["insertion_home"])
    out[:3, 3] = vector(config["rcm_world"]) - distance * axis
    return out


def shaft_command(config, point, axial_offset_m):
    """Inverse for a point distal to the port at a known offset along the shaft."""
    delta = vector(point) - vector(config["rcm_world"])
    d = unit(delta)
    basis = np.column_stack([config[k] for k in ("axis_home", "transverse_x", "transverse_y")])
    z, x, y = np.linalg.solve(basis, d)
    insertion = config["insertion_home"] + config["rcm_distance_home"] + np.linalg.norm(delta) - axial_offset_m
    q = (np.degrees(np.arctan2(x, z)), np.degrees(np.arctan2(y, z)), insertion)
    if not within_limits(q, shaft_limits(config)):
        raise ValueError("Point outside shaft workspace")
    return tuple(map(float, q))
