"""Verified JHU dVRK visual geometry and the moving jaw frames."""

import hashlib
import json
from functools import lru_cache
import numpy as np
from . import resource
from .mesh import grid, xyz, Mesh

AMBER = 17
GRAPHITE = 18


@lru_cache(maxsize=1)
def models():
    path = resource("visuals.npz")
    index = json.loads((resource("mesh_index.json")).read_text(encoding="utf8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != index["pack_sha256"]:
        raise ValueError("Prepacked dVRK geometry differs from the source manifest")
    with np.load(path, allow_pickle=False) as bank:
        return {key: bank[key] for key in bank.files}


def rotation(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _body(m, origin, axes, profile, kind, shade=0.0):
    # Surface of revolution with smooth axial shoulders and rounded retaining rings.
    path = np.array(profile, dtype=float)
    u, v = grid(len(path), 49)
    r = path[:, 1:2]
    p = xyz(path[:, :1], r * np.cos(2 * np.pi * v), r * np.sin(2 * np.pi * v))
    m.surface(p @ axes + origin, xyz(path[:, :1] / 23.0, v), kind, shade=shade, closed=True)


def split_cover(mesh):
    """Keep the translucent wrist shell out of the opaque Z and shadow passes."""
    data, idx = mesh.arrays()
    shell = data[idx[:, 0], 8] == AMBER

    def subset(mask):
        used, remap = np.unique(idx[mask].reshape(-1), return_inverse=True)
        batch = Mesh()
        batch.data.append(data[used])
        batch.tris.append(remap.reshape(-1, 3).astype("u4"))
        batch.count = len(used)
        return batch

    return subset(~shell), subset(shell)
