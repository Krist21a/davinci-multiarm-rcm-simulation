"""Simulation-only contact effects. All changes happen on a committed tick."""

from functools import lru_cache
import numpy as np
from .anatomy import hilum
from .structures import AtlasMesh
from .mesh import Mesh, ARTERY, DUCT
from .robot import capsule_gap

SIZE = 512


@lru_cache(maxsize=1)
def vascular():
    m = AtlasMesh()
    hilum(m, Mesh())
    # Extract exactly the curves used by the rendered tissue, including the
    # deep common duct. Keep the superficial clipped duct stump separate.
    out = []
    for part in m.data:
        if part[0, 8] not in (ARTERY, DUCT):
            continue
        artery = part[0, 8] == ARTERY
        if len(part) != 78 * 29 and not artery:
            continue
        p = part[:, :3].reshape((-1, 33 if artery else 29, 3))[:, :-1]
        center = p.mean(1)
        radius = np.linalg.norm(p - center[:, None], axis=2).mean(1)
        out.append((center[:-1], center[1:], np.maximum(radius[1:], radius[:-1]), artery))
    return out


def vessel_contact(parts):
    segments = np.array([(a, b, r) for group in parts for a, b, r in group], dtype=object)
    start, end, radii = (np.array(list(x)) for x in segments.T)
    flags = []
    for a, b, r, artery in vascular():
        # Reject separated bounding boxes before testing individual segments.
        low, high = a.min(0) - r.max(), a.max(0) + r.max()
        near = (
            (np.maximum(start, end) + radii[:, None] >= low)
            & (np.minimum(start, end) - radii[:, None] <= high)
        ).all(1)
        if not near.any():
            continue
        idx = np.flatnonzero(near)
        gap = capsule_gap(
            (
                np.repeat(start[idx], len(r), 0),
                np.repeat(end[idx], len(r), 0),
                np.tile(a, (len(idx), 1)),
                np.tile(b, (len(idx), 1)),
                np.repeat(radii[idx], len(r)) + np.tile(r, len(idx)),
            )
        )
        if gap.min() <= 0:
            flags.append(("artery" if artery else "common_duct", a[gap.argmin() % len(r)].copy()))
    return flags


@lru_cache(maxsize=128)
def stamp(radius):
    u = np.arange(-radius, radius + 1)
    r2 = (u[:, None] ** 2 + u[None, :] ** 2) / radius**2
    return (255 * np.clip(1.22 - r2 * 1.25, 0.0, 1.0) ** 1.4).astype("u1")


def paint(texture, u, v, channel, r):
    x, y = int(u * SIZE), int(v * SIZE)
    x0, y0 = max(0, x - r), max(0, y - r)
    x1, y1 = min(SIZE, x + r + 1), min(SIZE, y + r + 1)
    if x1 <= x0 or y1 <= y0:
        return
    dst = texture[y0:y1, x0:x1, channel]
    layer = stamp(r)[y0 - y + r : y1 - y + r, x0 - x + r : x1 - x + r]
    np.maximum(dst, layer, out=dst)
