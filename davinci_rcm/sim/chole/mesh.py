"""Compact indexed analytic meshes. X right, Y up, Z towards scope, mm."""

import numpy as np
from scipy.interpolate import CubicSpline

LIVER, SAC, FAT, BOWEL, WALL, ARTERY, DUCT, BED, FILM, FIBER = range(10)
STEEL, SHAFT, INSULATION, CLIP, JAW, CUTTER = range(10, 16)
pi = np.pi


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def grid(m, n):
    return np.meshgrid(np.linspace(0, 1, m), np.linspace(0, 1, n), indexing="ij")


def xyz(*vs):
    return np.stack(np.broadcast_arrays(*vs), -1)


def frames(tangents):
    t = unit(tangents)
    u = np.empty_like(t)
    u[0] = unit(np.cross(t[0], np.eye(3)[np.argmin(abs(t[0]))]))
    for i in range(1, len(t)):
        u[i] = unit(np.cross(t[i], np.cross(u[i - 1], t[i])))
    return u, np.cross(t, u)


class Mesh:
    def __init__(self):
        self.data = []
        self.tris = []
        self.count = 0

    def add(self, p, n, tex, kind, ao=1.0, shade=0.0, alpha=1.0, faces=None):
        shape = p.shape[:-1]
        if faces is None:
            idx = np.arange(np.prod(shape), dtype="u4").reshape(shape)
            a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
            faces = np.stack((a, b, c, a, c, d), -1).reshape(-1, 3)
        attrs = np.stack([np.broadcast_to(x, shape) for x in (kind, ao, shade, alpha)], -1)
        data = np.concatenate([p, n, tex, attrs], -1).reshape(-1, 12)
        self.data.append(data.astype("f4"))
        self.tris.append(np.asarray(faces + self.count, dtype="u4"))
        self.count += len(data)

    def surface(self, p, uv, kind, ao=1.0, shade=0.0, alpha=1.0, closed=False):
        du, dv = np.gradient(p, axis=(0, 1))
        if closed:
            dv[:, 0] = dv[:, -1] = 0.5 * (p[:, 1] - p[:, -2])
        self.add(p, unit(np.cross(du, dv)), uv, kind, ao, shade, alpha)

    def tube(self, path, radius, kind, sides=12, steps=0, ao=1.0, shade=0.0, alpha=1.0, rough=0.0):
        path = np.asarray(path, dtype=float)
        if steps:
            t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            u = np.linspace(0, t[-1], steps)
            path = CubicSpline(t, path)(u)
            if np.ndim(radius):
                radius = CubicSpline(t, radius)(u)
        a, b = frames(np.gradient(path, axis=0))
        u, v = grid(len(path), sides + 1)
        normal = a[:, None] * np.cos(2 * pi * v)[..., None] + b[:, None] * np.sin(2 * pi * v)[..., None]
        r = np.asarray(radius).reshape(-1, 1)
        r = r * (
            1.0
            + rough
            * (
                0.58 * np.cos(6 * pi * v + 13 * u)
                + 0.31 * np.sin(14 * pi * v - 20 * u)
                + 0.21 * np.cos(10 * pi * v + 43 * u)
            )
        )
        pos = path[:, None] + normal * r[..., None]
        uv = xyz(u * np.linalg.norm(np.diff(path, axis=0), axis=1).sum() / 53, v * 2 * pi * np.max(r) / 53)
        self.surface(pos, uv, kind, ao, shade, alpha, closed=True)

    def arrays(self):
        return np.concatenate(self.data), np.concatenate(self.tris)
