"""Remeshed inferior liver, clipped hilum and lobulated omental apron."""

import numpy as np
from numpy import sin, cos, exp, pi
from .anatomy import abdomen, hilum, adipose, liver_edge, gallbladder
from .mesh import Mesh, xyz, grid, unit, ARTERY, DUCT, LIVER, BED
from .tissue import field, template, LIFT, ROWS
from .atlas_shape import duct


class AtlasMesh(Mesh):
    def tube(self, path, radius, kind, **kw):
        if kind == DUCT:
            path, radius = duct(path, radius, 3079 if kw.get("steps") == 78 else 3080)
        super().tube(path, radius, kind, **kw)
        if kind in (ARTERY, DUCT) and kw.get("steps") == 47:
            crimp(self.data[-1], kind)


def crimp(vertices, kind):
    """Shape the actual closed remnants under the clips, including contact geometry."""
    rings = vertices.reshape(47, 33, -1)
    p = rings[..., :3]
    mid = p[:, :-1].mean(1, keepdims=True)
    # Distance back from the end along the registered remnant centreline.
    length = np.linalg.norm(np.diff(mid[::-1, 0], axis=0), axis=1)
    s = np.r_[0, np.cumsum(length)][::-1, None]
    clips = (3.36, 6.69) if kind == DUCT else (3.12,)
    neck = sum(exp(-(((s - d) / 0.81) ** 2)) for d in clips)
    folds = exp(-((s / 2.1) ** 2))
    a = np.linspace(0.0, 2 * pi, p.shape[1])[None, :]
    r = p - mid
    r[..., 2] *= 1.0 - 0.42 * neck - 0.21 * folds
    r[..., :2] *= (1.0 + 0.15 * neck)[..., None]
    r *= (1.0 + folds * (0.11 * sin(4 * a + s) + 0.057 * cos(7 * a - 1.36 * s)))[..., None]
    p[:] = mid + r
    p[..., 2] -= folds * (0.28 + 0.13 * sin(3.46 * s))
    du, dv = np.gradient(p, axis=(0, 1))
    dv[:, 0] = dv[:, -1] = 0.5 * (p[:, 1] - p[:, -2])
    rings[..., 3:6] = unit(np.cross(du, dv))
    rings[..., 9] *= 1.0 - 0.34 * neck
    rings[..., 10] = folds - neck


def liver(m):
    u, v = grid(411, 224)
    # Concentrate samples around the turning lip and the exposed plate.
    t = 41.0 * v + 58.0 * v**3 - 17.0
    x = (u - 0.5) * (135.0 + 272.0 * (u - 0.5) ** 2)
    roll = np.minimum(0.0, t) / 7.0
    y = liver_edge(x) + np.maximum(t, 0.0) + 7.0 * sin(roll)
    z = field(x, y)
    underside = np.minimum(0.0, cos(roll))
    z += 2.0 * (7.6 + 1.4 * sin(x * 0.124)) * underside
    groove = exp(-(((x + 34 - 0.37 * y + 0.007 * y * y + 1.5 * sin(0.24 * y)) / 3.3) ** 2))
    ao = (1.0 - 0.34 * groove) * (1.0 - 0.31 * exp(-(((x - 2) / 24) ** 2) - ((y - 5) / 12) ** 2))
    ao *= np.clip(1.0 + roll * 0.26, 0.28, 1.0)
    m.surface(
        xyz(x, y, z),
        xyz(x / 68, (t + 0.18 * x) / 68),
        LIVER,
        ao,
        0.41 * sin(0.071 * x - 0.11 * y) + 0.3 * groove,
    )


def skirts(m, rng):
    # Interleaved translucent tags anchored along both lips of the opened bed.
    # Each narrow band has its own width, attachment angle and folded free edge.
    u, v = grid(15, 11)
    for i in range(198):
        cx = rng.uniform(-21.5, 22.1)
        cy = -9.3 + 0.113 * cx + 1.24 * sin(0.317 * cx) + rng.normal(0, 2.42)
        length = rng.uniform(0.5, 4.8)
        width = rng.uniform(0.12, 1.24)
        phase = rng.random() * 6.28
        x = (
            cx
            + width * (u - 0.5) * (1.32 - 0.93 * v)
            + v * length * (0.14 + 0.31 * sin(phase))
            + 0.125 * v * sin(5 * v + phase)
        )
        y = cy + v * length + 0.27 * width * sin(4 * u + phase)
        z = (
            field(x, y)
            + 0.052
            + v * rng.uniform(0.18, 0.92)
            + sin(pi * v) * (0.13 + 0.08 * sin(5 * u + phase))
        )
        opacity = (0.26 + 0.18 * cos(5 * u + phase)) * np.maximum(0.0, sin(pi * u) * sin(pi * v)) ** 0.39
        m.surface(xyz(x, y, z), xyz(0.02 * x + 0.02 * u, 0.03 * y), BED, 0.94, 0.32 * sin(phase), opacity)

    # Lobulated folds of fatty fascia over the insertions. They lie over the
    # contact surface and retract locally as the supporting bundles release.
    u, v = grid(19, 23)
    data = template()
    span = data["top"] - data["bottom"]
    for idx in range(0, len(data["bottom"]), 3 * ROWS):
        root = idx + int(rng.integers(ROWS))
        cx, cy = data["bottom"][root, :2]
        dx, dy = span[root, :2]
        width = rng.uniform(0.57, 1.61)
        length = rng.uniform(1.9, 5.8)
        phase = rng.random() * 2 * pi
        x = cx + width * (2 * u - 1) * (1 - 0.32 * v) + 0.37 * sin(6 * v + phase)
        x += v * length * np.clip(dx / max(1.0, dy), -0.31, 0.31)
        y = cy - 1.13 + v * length + 0.31 * sin(8 * u + 1.6 * v + phase)
        window = np.maximum(0, sin(pi * u) * sin(pi * v))
        ridge = 0.13 * sin(16 * u + 4.1 * v + phase) + 0.12 * cos(13 * v + 5 * u)
        h = window**0.63 * (rng.uniform(0.38, 0.91) + ridge)
        z = field(x, y) + 0.046 + h
        opacity = window**0.47 * rng.uniform(0.53, 0.92)
        m.surface(xyz(x, y, z), xyz(x / 28, y / 32), BED, 0.92, 2.0 + h, opacity)


def apron(m, rng):
    for info in [
        ((-50, -27), (32, 19), -0.29, 1.8, -0.22),
        ((-30, -32.5), (24, 13), 0.31, 2.55, 0.19),
        ((-53, -12), (25, 11), -0.09, -0.46, 0.15),
        ((-27, -21), (17, 9), 0.4, -4.45, 0.42),
        ((-21, -25), (15, 7), 0.41, -1.24, 0.39),
        ((-19, -17), (10, 5.5), -0.24, -2.66, 0.52),
        ((-11, -35), (24, 12), -0.12, -3.4, 0.22),
        ((18, -36), (31, 13), -0.18, -3.8, 0.16),
        ((51, -22), (31, 18), 0.38, 0.15, -0.12),
        ((66, -10), (26, 11), 0.8, 1.82, 0.31),
    ]:
        adipose(m, rng, *info)


def build():
    solid, film = AtlasMesh(), Mesh()
    rng = np.random.default_rng(32721)
    # Front-to-back batches allow GL to reject the expensive covered tissue.
    gallbladder(solid, LIFT)
    hilum(solid, film)
    apron(solid, rng)
    liver(solid)
    abdomen(solid)
    skirts(film, rng)
    return solid, film
