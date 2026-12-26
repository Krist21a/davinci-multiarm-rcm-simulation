"""Deterministic, tileable tissue maps. No photographic backgrounds or baked lighting."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from PIL import Image, ImageDraw


def _noise(rng, n, res):
    x = np.arange(res, dtype="f4") * (n / res)
    field = rng.standard_normal((n, n), dtype=np.float32)
    field = map_coordinates(field, np.meshgrid(x, x, indexing="ij"), order=1, mode="grid-wrap")
    field = gaussian_filter(field, max(0.4, 0.17 * res / n), mode="wrap")
    return field / field.std()


def _vessels(rng, n, kind):
    # Two-times coverage sampling. Branch widths taper and the daughter branches
    # have independent changes of curvature and optical density.
    side = 2 * n
    canvas = Image.new("L", (side, side))
    pen = ImageDraw.Draw(canvas)

    def branch(x, y, a, length, thick, level, density):
        segments = max(4, round(length * 0.24))
        da = rng.uniform(-0.02, 0.02)
        next_fork = rng.uniform(0.14, 0.42)
        sign = rng.choice([-1, 1])
        for j in range(segments):
            t = (j + 0.5) / segments
            da = 0.66 * da + rng.normal(0, 0.026)
            a += da + rng.normal(0, 0.10)
            w = thick * (1.0 - 0.79 * t)
            ds = length / segments
            nx, ny = x + ds * np.cos(a), y + ds * np.sin(a)
            if level and t > next_fork:
                branch(
                    x,
                    y,
                    a + sign * rng.uniform(0.38, 1.02),
                    length * rng.uniform(0.27, 0.62),
                    w * rng.uniform(0.53, 0.87),
                    level - 1,
                    density * 0.94,
                )
                sign *= -1
                next_fork += rng.uniform(0.15, 0.34)
            v = int(np.clip(density * min(1, w * 1.3) * (1.0 - 0.52 * t), 0, 255))
            width = max(1, round(w * 2))
            px, py = 2 * (x % n), 2 * (y % n)
            for i in [0, side] if px < 32 else ([0, -side] if px > side - 32 else [0]):
                for k in [0, side] if py < 32 else ([0, -side] if py > side - 32 else [0]):
                    pen.line((px + i, py + k, px + i + 2 * (nx - x), py + k + 2 * (ny - y)), v, width=width)
            x, y = nx, ny

    for _ in range(255):
        branch(
            *rng.random(2) * n,
            rng.uniform(-3.14, 3.14),
            rng.uniform(30, 123),
            rng.uniform(0.6, 1.75),
            2,
            rng.uniform(90, 206),
        )
    if kind == "sac":
        # Parallel to a long axis in UV, with small circumferential tributaries.
        for start in (30, 312, 374, 521, 637, 735, 916):
            branch(
                22, start, rng.uniform(-0.33, 0.28), rng.uniform(490, 880), rng.uniform(3.4, 6.5), 4, 249
            )
        for _ in range(17):
            branch(
                rng.uniform(50, 1023),
                rng.choice([255, 700]),
                rng.uniform(-2.4, -0.8),
                rng.uniform(175, 455),
                rng.uniform(1.9, 3.5),
                3,
                217,
            )
        # A main arbor spreading along the arc of the distended surface.
        for x, y, a in [(0, 452, 0.12), (83, 440, 0.46), (695, 277, 1.37), (927, 638, 3.33)]:
            branch(x, y, a, 675 if x < 85 else 377, 6.3 if x == 0 else 3.7, 4, 238)
    else:
        for _ in range(20):
            branch(
                *rng.random(2) * n,
                rng.uniform(-3.14, 3.14),
                rng.uniform(155, 420),
                rng.uniform(1.8, 4.8),
                3,
                rng.uniform(161, 245),
            )
    coverage = np.asarray(canvas, dtype=np.float32).reshape(n, 2, n, 2).mean((1, 3)) / 255
    return gaussian_filter(coverage, 0.47, mode="wrap")


def maps(n=1024):
    rng = np.random.default_rng(415002)
    noise = [_noise(rng, k, n) for k in (8, 18, 39, 83, 166, 354, 679)]
    broad = noise[0] + 0.58 * noise[1] + 0.26 * noise[2] + 0.13 * noise[3]
    medium = noise[2] + 0.68 * noise[3] + 0.43 * noise[4] + 0.24 * noise[5]
    grain = noise[4] + 0.79 * noise[5] + 0.7 * noise[6]

    def pack(*channels):
        return np.clip(255 * np.stack(channels, axis=-1), 0, 255).astype("u1")

    vessels = [_vessels(rng, n, k) for k in ("serosa", "sac")]

    def halo(b):
        return gaussian_filter(b, 2.6, mode="wrap") * 1.8

    height = 0.83 * broad + 0.33 * medium + 0.086 * grain + 0.025 * noise[6]

    def dx(h, axis):
        return np.roll(h, -1, axis=axis) - np.roll(h, 1, axis=axis)

    return (
        pack(0.5 + 0.155 * broad, 0.5 + 0.152 * medium, 0.5 + 0.153 * grain, 0.5 + 0.19 * noise[6]),
        pack(*vessels, *(halo(b) for b in vessels)),
        pack(
            0.5 + dx(height, 1),
            0.5 + dx(height, 0),
            0.5 + dx(halo(vessels[1]), 1) * 1.45,
            0.5 + dx(halo(vessels[1]), 0) * 1.45,
        ),
    )
