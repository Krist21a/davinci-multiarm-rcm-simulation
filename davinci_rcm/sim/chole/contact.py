"""Finite, moving jaw/edge proxies, mm. No contact state enters the planner."""

import numpy as np
from .distal import rotation
from .robot import HINGE
from .tissue import NU, NV, STEP

# Rounded lines fitted to the JHU visual meshes in their local yaw frames.
# Each forceps has two separated rails per leaf to keep its fenestration open.
NC = 17
LOCAL = 161
SAMPLES = 2
NUC = (NU - 1) // SAMPLES + 1
NVC = 158


def probes(poses, jaws, codes):
    caps = []

    def add(a, b, r, arm):
        caps.append((*a, r, *b, arm))

    for i, code in enumerate(codes):
        p = poses[i]
        add(p.pitch, p.yaw, 3.55, i)
        if code == "183":
            a = (
                np.array(
                    [
                        [0.0, 1.0, 0.87],
                        [0.0, 6.4, 0.87],
                        [0.0, 9.6, 0.87],
                        [-1.82, 11.14, 0.87],
                        [-2.31, 12.72, 0.87],
                        [-1.43, 14.57, 0.87],
                        [1.30, 15.59, 0.87],
                    ]
                )
                @ p.basis.T
                + p.yaw
            )
            for start, end, r in zip(a[:-1], a[1:], (1.78, 1.03, 0.61, 0.61, 0.61, 0.56)):
                add(start, end, r, i)
            continue
        for s in (-1, 1):
            axis = p.basis @ rotation(-s * 0.5 * jaws[i])
            hinge = p.yaw
            if code == "179":
                hinge = hinge + HINGE * (p.basis[:, 1] - axis[:, 1])
                a = (
                    np.array(
                        [
                            [1.19 * s, 2.85, -0.61],
                            [0.91 * s, 6.4, -0.73],
                            [0.54 * s, 9.89, -0.03],
                            [0.22 * s, 12.74, 1.19],
                        ]
                    )
                    @ axis.T
                    + hinge
                )
                for j, r in enumerate((0.91, 0.71, 0.47)):
                    add(a[j], a[j + 1], r, i)
            elif code == "172":
                a = (
                    np.array([[1.45 * s, 3.8, -0.97], [0.98 * s, 13.0, 0.69], [0.47 * s, 20.68, -1.39]])
                    @ axis.T
                    + hinge
                )
                add(a[0], a[1], 1.12, i)
                add(a[1], a[2], 0.72, i)
            else:
                if code == "093":
                    hinge = hinge + p.basis[:, 1] * (7.7 - 2.100845 * jaws[i])
                for side in (-1, 1):
                    a = (
                        np.array([[1.2 * s, 4.0, 1.8 * side], [0.64 * s, 20.39, 1.13 * side]]) @ axis.T
                        + hinge
                    )
                    add(a[0], a[1], 0.79, i)
    assert len(caps) == NC
    return np.array(caps, dtype="f4").reshape(-1, 4)


def quadrature(d):
    # Each surface sample transfers its contact to the same four material
    # points as the visible wall. Deterministic gather, no floating atomics.
    ix = (np.arange(0, NU, SAMPLES)[:, None] * NV + np.arange(0, NV - 1)).ravel()
    assert ix.size == NUC * NVC
    ix = ix[NVC - 1 : 1 - NVC]  # each collapsed pole contributes once
    ids, weights = d["ids"][ix], d["w"][ix]
    deg = np.bincount(ids.ravel(), minlength=len(d["x"]))
    off = np.r_[0, np.cumsum(deg)].astype("i4")
    order = np.argsort(ids.ravel(), kind="stable").astype("i4")
    normals = d["skin"].reshape(NU, NV, 3)
    du, dv = np.gradient(normals, axis=(0, 1))
    n = np.cross(du, dv).reshape(-1, 3)[ix]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-6)
    n[0] = [-1, 0, 0]
    n[-1] = [1, 0, 0]
    return ids, weights, ix, off, order, n


def traction_map(roots):
    # Smooth footprint of the local attachments on a .5 mm grid.
    from scipy.sparse import csr_matrix

    origin = (LOCAL - 1) * 0.5
    x, y = roots[:, :2].T / STEP + origin
    di, dj = np.mgrid[-9:10, -9:10].reshape(2, -1)
    a, b = x.astype(int)[:, None] + di, y.astype(int)[:, None] + dj
    r2 = (x[:, None] - a) ** 2 + (y[:, None] - b) ** 2
    m = csr_matrix(
        (
            np.exp(-r2 * 0.054).astype("f4").ravel(),
            ((a * LOCAL + b).ravel(), np.repeat(np.arange(len(x)), len(di))),
        ),
        shape=(LOCAL**2, len(x)),
    )
    m.data /= np.repeat(np.maximum(np.asarray(m.sum(1)).ravel(), 17.0), np.diff(m.indptr))
    return m
