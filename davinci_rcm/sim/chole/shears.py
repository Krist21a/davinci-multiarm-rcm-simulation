"""420179 geometry in the yaw frame. Lengths in mm, total aperture in radians."""

from functools import lru_cache
import numpy as np
from .distal import models, rotation


HINGE = 2.45
PIN = np.array([0.0, HINGE, 0.0])
OPEN = 0.68
MAX_STEP = 0.08
STATIONS = 20
TIPS = 8 + STATIONS
PROBE_SIZE = TIPS + 4


def ramp(start, target):
    """Finite, reversible stroke sampled at the same rate as the encoders."""
    count = max(1, int(np.ceil(1.5 * abs(target - start) / MAX_STEP)))
    u = np.arange(1, count + 1) / count
    values = start + (target - start) * (u * u * (3.0 - 2.0 * u))
    values[-1] = target
    return values


def stroke(start, target):
    """Slow the last few degrees where the edge intersection travels fastest."""
    if target >= start:
        return ramp(start, target)
    angles = np.linspace(start, target, 257)
    curve = profile()[::-1]
    radius = np.interp(angles, curve[:, 2], curve[:, 0])
    travel = np.hypot(np.diff(angles) / 0.073, np.diff(radius) / 0.60)
    distance = np.r_[0.0, travel.cumsum()]
    count = max(4, int(np.ceil(distance[-1])) + 2)
    speed = np.ones(count)
    speed[:2] = speed[-1:-3:-1] = [0.25, 0.75]
    values = np.interp(speed.cumsum() * distance[-1] / speed.sum(), distance, angles)
    values[-1] = target
    return values


def leaf_frame(pose, opening, leaf):
    """Blade 1 is on +X, blade 2 on -X. Both revolve about the same pin."""
    axes = pose.basis @ rotation((-0.5 if leaf == 1 else 0.5) * opening)
    origin = pose.yaw + (pose.basis - axes) @ PIN
    return origin, axes


@lru_cache(maxsize=1)
def edges():
    # Intersect both actual triangle soups with transverse planes. Sampling
    # vertices alone misses the long straight bevels between CAD sections.
    out = []
    for leaf, side in ((1, 1), (2, -1)):
        key = f"tip_179_{leaf}"
        tri = models()[key][:, :3][models()[key + "_faces"]].astype(float)
        a = tri.reshape(-1, 3)
        b = np.roll(tri, -1, axis=1).reshape(-1, 3)
        points = []
        for y in np.linspace(3.5, 13.0, STATIONS):
            crossing = (a[:, 1] < y) != (b[:, 1] < y)
            p, q = a[crossing], b[crossing]
            t = (y - p[:, 1]) / (q[:, 1] - p[:, 1])
            section = p + t[:, None] * (q - p)
            points.append(section[np.argmin(side * section[:, 0])])
        out.append(points)
    return np.asarray(out)


@lru_cache(maxsize=1)
def profile():
    # A cutting edge crosses the centre plane when the half-opening equals
    # its polar angle about the pin. Z follows the curved mating surfaces.
    a, b = edges() - PIN
    overbite = (b[:, 0] - a[:, 0]) * 0.5
    s = np.hypot(a[:, 1], overbite)
    angle = 2.0 * np.arctan2(overbite, a[:, 1])
    if not (np.all(np.diff(s) > 0) and np.all(np.diff(angle) < 0)):
        raise ValueError("Ambiguous 420179 cutting edge")
    return np.column_stack((s, 0.5 * (a[:, 2] + b[:, 2]), angle))


def front(opening):
    curve = profile()[::-1]
    return float(np.interp(opening, curve[:, 2], curve[:, 0]))


def tips(pose, opening):
    pair = []
    for leaf, edge in enumerate(edges(), 1):
        origin, axes = leaf_frame(pose, opening, leaf)
        pair.append(origin + axes @ edge[-1])
    return np.asarray(pair)


def swept_points(tool):
    """Sharp metal over the liver bed, excluding the void between blades."""
    end = tool[TIPS + 2:]
    points = np.vstack((end, 0.5 * (tool[TIPS:TIPS + 2] + end)))
    lo, hi = tool[7, :2]
    if tool[6, 0] == 2 and hi > lo:
        r = np.linspace(lo, hi, 4)
        curve = profile()
        z = np.interp(r, curve[:, 0], curve[:, 1])
        arc = tool[2] + r[:, None] * tool[4] + z[:, None] * tool[5]
        points = np.vstack((points, arc))
    return points


def segments(pose, opening):
    """Three rounded blade sections per leaf for contact and clearance."""
    for leaf, side in ((1, 1), (2, -1)):
        origin, axes = leaf_frame(pose, opening, leaf)
        # Offset the centre lines to opposite sides of the mating surface.
        points = np.array([
            [0.28 * side, 2.72, 0.07 - side * 0.82],
            [0.24 * side, 6.51, -0.29 - side * 0.60],
            [0.18 * side, 10.03, 0.30 - side * 0.47],
            [0.09 * side, 12.76, 1.56 - side * 0.31],
        ]) @ axes.T + origin
        for a, b, r in zip(points[:-1], points[1:], (1.31, 0.96, 0.76)):
            yield a, b, r
