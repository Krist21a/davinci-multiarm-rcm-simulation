"""Baked inner and outer jaw surfaces, measured in the rigid leaf frame (mm)."""

import hashlib
import json
from functools import lru_cache
import numpy as np
from .distal import rotation
from . import resource


@lru_cache(maxsize=1)
def atlas():
    info = json.loads(resource("contact.json").read_text(encoding="utf8"))
    file = resource("contact.npz")
    if hashlib.sha256(file.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("Invalid instrument bake")
    with np.load(file, allow_pickle=False) as f:
        return {k: f[k] for k in f}


@lru_cache(maxsize=3)
def surfaces(code):
    return np.stack([atlas()[code + "_" + key] for key in ("minus", "plus")])


def frames(pose, opening, code):
    origin = pose.yaw
    if code == "093":
        origin = origin + (7.7 - 2.100845 * opening) * pose.basis[:, 1]
    return np.array([[origin, *(pose.basis @ rotation(-side * opening * 0.5)).T] for side in (-1, 1)], "f4")


def profiles(codes):
    from scipy.ndimage import gaussian_filter1d

    a = np.concatenate([surfaces(codes[i]) for i in (0, 2)])
    valid = np.pad((a[..., 0] > -7.0).astype("f4"), ((0, 0), (5, 5), (5, 5)))
    w = sum(valid[:, i : i + 288, j : j + 161] for i in range(0, 11, 2) for j in range(0, 11, 2)) / 36.0
    # Subtract the local rail envelope along the leaf. Invalid samples
    # (including the window) must never contribute to that envelope.
    solid = (a[..., 0] > -7.0).astype("f4")
    mean = gaussian_filter1d(a[..., 0] * solid, 5.0, axis=1)
    mean /= np.maximum(1.0e-6, gaussian_filter1d(solid, 5.0, axis=1))
    crown = np.clip((mean - a[..., 0]) / 0.19, 0.0, 1.0) * solid
    return np.concatenate([a, w[..., None], crown[..., None]], axis=-1).reshape(-1, 4)


def bonds(n):
    rng = np.random.default_rng(494)
    field = rng.standard_normal((n // 8, 8))
    for _ in range(4):
        pad = np.pad(field, 1, mode="edge")
        field = (
            0.53 * field
            + 0.16 * (pad[2:, 1:-1] + pad[:-2, 1:-1])
            + 0.075 * (pad[1:-1, 2:] + pad[1:-1, :-2])
        )
    grain = np.tanh(field.ravel() * 2.1)
    rip = rng.random(n)
    return np.column_stack(
        [
            0.664 + 0.049 * grain + 0.035 * (rip - 0.5),
            1.0 + 0.12 * grain,
            0.04 + 0.18 * rip + 0.042 * (1.0 + grain),
            grain,
        ]
    ).astype("f4")


def sample(p, frame, leaf, side):
    coords = (p - frame[0]) @ frame[1:].T
    x, y, z = coords.T
    x = x * side
    u = np.rint((y - 10.0) * 25.0).astype(int)
    v = np.rint((z + 3.2) * 25.0).astype(int)
    valid = (u >= 0) & (u < 288) & (v >= 0) & (v < 161)
    inner, outer = leaf[u.clip(0, 287), v.clip(0, 160)].T
    valid &= (inner > -7.0) & (x > 0.0) & (x < outer + 0.36)
    return np.where(valid, x - inner, -8.0), coords


def patch(skin, points, exterior, pose, opening, code):
    """The same two-sided check for randomized starts and runtime grasps."""
    empty = np.zeros(len(points), bool)
    for j, (frame, leaf) in enumerate(zip(frames(pose, opening, code), surfaces(code))):
        depth, _ = sample(skin, frame, leaf, 2 * j - 1)
        if np.count_nonzero(depth > 0.0) < 3:
            return empty
    rel = pose.to_local(points)
    pick = exterior & (rel[:, 1] > -6.5) & (rel[:, 1] < 0.78)
    pick &= (np.abs(rel[:, 2]) < 2.46) & (np.abs(rel[:, 0]) < 2.26)
    if np.sum(rel[pick, 0] < -0.03) < 2 or np.sum(rel[pick, 0] > 0.03) < 2:
        return empty
    return pick


def preloaded(d, codes, dock=None):
    """Seat the superficial cuff along the original dock axes, in material space.

    The deep tetrahedra retain their reference configuration. A released cuff
    recovers the same relaxed geometry as the original M3 tissue.
    """
    from .robot import Dock
    from .tissue import NU, NV

    if dock is None:
        dock = Dock("hook" if codes[0] == "049" else "scissors")
    skin = d["skin"].copy()
    for arm, span, length in ((0, 17, 2.7), (2, 10, 0.66)):
        pose = dock.fk(arm, dock.initial[arm])
        rings = skin.reshape(NU, NV, 3)[:: 1 - arm][:span]
        s = np.arange(span)[:, None] / span
        weight = (1 - s) ** 2 * (1 + 2 * s)
        p = (rings - pose.tip) @ pose.basis
        p[:, :, 1] -= length * weight
        p[:, :, 0] -= weight * (0.36 * p[:, :, 0] + 0.64 * p[:, :, 0].mean(1, keepdims=True))
        p[:, :, 2] -= weight * 0.77 * p[:, :, 2].mean(1, keepdims=True)
        rings[:] = p @ pose.basis.T + pose.tip
    return dict(d, skin=skin, relax=d["relax"] + (d["skin"] - skin))
