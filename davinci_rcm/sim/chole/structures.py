"""Remeshed inferior liver, clipped hilum and lobulated omental apron."""

import numpy as np
from numpy import sin, cos, exp, pi
from .anatomy import abdomen, hilum, adipose, liver_edge, gallbladder
from .mesh import Mesh, xyz, grid, DUCT, LIVER, BED
from .tissue import field, LIFT
from .atlas_shape import duct


class AtlasMesh(Mesh):
    def tube(self, path, radius, kind, **kw):
        if kind == DUCT:
            path, radius = duct(path, radius, 3079 if kw.get("steps") == 78 else 3080)
        return super().tube(path, radius, kind, **kw)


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
