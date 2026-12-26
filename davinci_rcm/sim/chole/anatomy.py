"""Two static anatomical states sharing a common local field and material IDs.
Analytic research phantom, not segmented patient data. No tissue solver in M1.
"""

import numpy as np
from numpy import sin, cos, exp, pi
from scipy.interpolate import CubicSpline
from .mesh import grid, xyz, SAC, FAT, BOWEL, WALL, ARTERY, DUCT, FILM, CLIP


def gauss(x):
    return exp(-x * x)


def liver_edge(x):
    # The lateral margins turn back at different depths. Preserve the seat
    # under the traction corridor, including the original attachment heights.
    side = np.clip((abs(x - 2.5) - 17.5) / 9, 0, 1)
    side = side**2 * (3 - 2 * side)
    return (
        -12.8
        + 3.6 * sin(x * 0.068 + 0.29)
        + 6.9 * gauss((x + 32) / 6.5)
        + 0.004 * (x - 6) ** 2
        + side * (
            3.7 * gauss((x - 35) / 3.9)
            - 3.1 * gauss((x - 27) / 7.4)
            + 2.2 * gauss((x + 27) / 2.3)
            - 2.9 * gauss((x + 43) / 7.9)
            + 0.48 * cos(0.43 * x + 0.58 * sin(0.23 * x))
        )
    )


def capsule_folds(x, y):
    """Oblique folds with a recessed centre and one raised, tapering rim."""
    out = 0.0
    for cx, cy, skew, bend, length, width, depth in (
        (-29, -7, -0.31, 0.009, 15, 1.53, 2.7),
        (-39, 7, 0.37, -0.005, 19, 2.05, 2.4),
        (-20, 18, -0.47, -0.008, 11, 1.23, 1.5),
        (34, -4, 0.27, -0.007, 16, 1.92, 3.7),
        (45, 5, -0.39, 0.012, 10, 1.46, 1.9),
        (23, 21, 0.28, 0.011, 18, 1.61, 2.1),
        (-24, 1, 0.51, -0.018, 9, 1.13, 1.35),
        (30, 9, -0.37, 0.016, 12, 1.29, 1.86),
        (42, 18, 0.59, -0.009, 20, 2.74, 2.25),
    ):
        t = (y - cy) / length
        gap = x - cx + (y - cy) * (skew + bend * (y - cy)) + 0.48 * sin(5.3 * t + cx)
        s = gap / (width * (1.0 + 0.26 * sin(3.4 * t)))
        lip = 1.68 + 0.33 * cos(4.8 * t + cy)
        out += depth * gauss(t) * (0.37 * gauss((s - lip) / 1.54) - gauss(s))
    out += 1.56 * gauss((x + 32 + 0.44 * y) / 9.7) * gauss((y - 8) / 15.3)
    out -= 1.97 * gauss((x - 38 - 0.39 * y) / 8.6) * gauss((y + 2) / 10.1)
    lateral = np.clip((abs(x - 3.0) - 18.0) / 7, 0, 1)
    return out * lateral**2 * (3.0 - 2.0 * lateral)


def liver_z(x, y):
    return (
        -3.3
        + 0.058 * x
        - 0.0048 * (x - 6) ** 2
        + 0.128 * y
        + 2.3 * sin(0.11 * x + 0.045 * y)
        + 2.4 * sin(0.126 * y - 0.029 * x)
        - 5.7 * gauss((x - 4) / 19) * gauss((y - 3) / 14)
        + 3.85 * gauss((x - 19) / 14) * gauss((y + 6) / 9)
        - 6.1 * gauss((x + 34 - 0.37 * y + 0.007 * y * y + 1.5 * sin(0.24 * y)) / 3.1)
        - 3.3 * gauss((x - 42.0 + 0.27 * y + 2.5 * sin(0.13 * y)) / 4.5) * gauss((y - 8) / 18)
        + 0.23 * cos(0.4 * y + 0.21 * x)
        + 0.13 * cos(0.51 * x - 0.29 * y)
    )


def abdomen(m):
    u, v = grid(121, 101)
    x, y = (u - 0.5) * 560, (v - 0.5) * 466
    z = -68 + 0.0012 * (x * x + y * y) + 6 * sin(0.08 * x + 0.061 * y) + 2 * sin(0.11 * x - 0.27 * y)
    m.surface(xyz(x, y, z), xyz(x / 80, y / 80), WALL, 0.78)
    # Overlapping convolutions, partly hidden below the liver and peritoneal apron.
    for path, r in [
        (
            [
                (-109, -34, -17),
                (-76, -36, -19),
                (-42, -22, -26),
                (2, -34, -29),
                (32, -28, -24),
                (67, -7, -21),
                (108, 7, -16),
            ],
            17,
        ),
        (
            [
                (-87, -71, -9),
                (-58, -52, -16),
                (-21, -51, -11),
                (25, -45, -12),
                (46, -32, -11),
                (77, -24, -6),
                (98, -39, -8),
            ],
            15,
        ),
        ([(-117, -51, -10), (-82, -32, -8), (-74, -5, -7), (-85, 19, -11), (-118, 40, -9)], 16),
        ([(111, -70, -9), (83, -62, 3), (65, -49, 1), (44, -45, -1), (21, -69, -3)], 14),
        (
            [(-96, -77, 7), (-54, -65, -1), (-43, -47, -6), (-5, -46, -3), (24, -59, 0), (103, -76, -14)],
            12.6,
        ),
    ]:
        m.tube(path, r, BOWEL, sides=52, steps=110, rough=0.066, ao=0.84)


def adipose(m, rng, center, span, angle, depth, seed_tone):
    from scipy.spatial import cKDTree

    # A continuous lobulated fascia sheet, including fine wrinkles at the rounded lip.
    u, v = grid(135, 91)
    a, b = (u - 0.5) * 2, (v - 0.5) * 2
    sx, sy = span
    X, Y = a * sx, b * sy
    x = center[0] + X * cos(angle) - Y * sin(angle)
    y = center[1] + X * sin(angle) + Y * cos(angle)
    rim = a * a + b * b + 0.045 * sin(6 * a + 1) * sin(9 * b) + 0.046 * sin(11 * a + 11 * b)
    h = np.zeros(a.shape)
    for radius, amount, gain in ((0.28, 43, 1.11), (0.115, 261, 0.66), (0.054, 437, 0.23)):
        scale = radius * sy
        for _ in range(amount):
            ci, cj = rng.uniform(-1, 1, 2)
            sd = rng.uniform(0.6, 1.4) * scale
            i, j = int((ci + 1) * 67), int((cj + 1) * 45)
            w, q = round(2.8 * sd / sx * 67) + 1, round(2.8 * sd / sy * 45) + 1
            sl = np.s_[max(0, i - w) : i + w + 1, max(0, j - q) : j + q + 1]
            d = ((X[sl] - ci * sx) / sd) ** 2 + ((Y[sl] - cj * sy) / sd) ** 2
            h[sl] += gain * rng.uniform(0.55, 1.8) * np.exp(-0.93 * d)
    h -= np.mean(h)
    # Draw the septa from uneven groups of local lobules. The height and
    # tone share these boundaries, and a separate seed leaves all later
    # tissue placement unchanged.
    sites = np.random.default_rng(6512 + int(31 * sx + 13 * sy + center[0]))
    count = max(12, int(sx * sy * 0.23))
    centers = sites.uniform([-sx, -sy], [sx, sy], (count, 2))
    patch = sites.choice(count, size=count // 2)
    centers = np.vstack([centers, centers[patch] + sites.normal(0.0, 1.71, (len(patch), 2))])
    sampling = xyz(
        X + 0.53 * sin(0.61 * Y + angle) + 0.21 * h, Y + 0.48 * cos(0.72 * X - 0.37 * Y) - 0.18 * h
    )
    distance, group = cKDTree(centers).query(sampling, k=2)
    crease = np.exp(-(((distance[..., 1] - distance[..., 0]) / 0.64) ** 2))
    plump = sites.uniform(0.19, 0.74, len(centers))[group[..., 0]]
    crown = plump * np.exp(-0.19 * distance[..., 0] ** 2)
    relief = (crown - 0.33 * crease - 0.074) * np.clip(1.28 - rim, 0.0, 1.0)
    # One winding septum gathers adjacent lobules. Smaller folds branch
    # asymmetrically, changing both the surface normal and the visible tone.
    bend = Y + 0.24 * X + 1.21 * sin(0.35 * X + angle) - sites.uniform(-0.32, 0.32) * sy
    branch = bend - 0.57 * X - 1.67 * cos(0.23 * X)
    fold = gauss(bend / 1.14) * gauss(a / 0.83) + 0.68 * gauss(branch / 0.72) * gauss((a - 0.3) / 0.4)
    group = gauss((bend - 2.15) / 2.31) * gauss((a + 0.27) / 0.52)
    h += relief * (0.71 + 0.54 * group) + 0.91 * group - 1.13 * fold
    h += 0.104 * sin(0.91 * x + 1.3 * y) * sin(1.41 * x - 0.72 * y) + 0.06 * cos(0.32 * x + 2.48 * y)
    z = depth + h - 2.4 * rim - 17 * np.maximum(0.0, rim - 0.63) ** 1.29 - 15 * np.maximum(0.0, rim - 0.9)
    # Roll the square boundaries underneath the visible surface.
    z -= 21 * (a**16 + b**16)
    ao = np.clip(1.0 + 0.1 * h - 0.45 * rim, 0.34, 1.15)
    ao *= (1.0 - 0.15 * crease) * (1.0 - 0.19 * fold)
    tint = seed_tone + 0.26 * h + 0.73 * relief + 0.43 * group - 0.67 * fold
    m.surface(xyz(x, y, z), xyz(x / 53, y / 53), FAT, ao, tint)


def hilum(m, film):
    # A short clipped pair of remnants. All cut ends are closed and dry in M1.
    for kind, offset, r in ((DUCT, 0.0, 1.91), (ARTERY, 5.3, 1.12)):
        base = np.array([-24.2 + offset, -19.53 + 0.48 * offset, -0.34])
        p = np.array(
            [
                [-10, -12, -10],
                [-5, -6, -5],
                [-2, -2, -2],
                [0, 0, 0],
                [2.1, 2.7, 1.4],
                [3.2, 4.7, 2.1],
                [3.5, 5.1, 2.3],
                [3.6, 5.3, 2.4],
            ]
        )
        if kind == ARTERY:
            p[:, 0] -= np.linspace(-1, 2, len(p))
        profile = np.array([1.17, 1.11, 1.08, 0.84, 0.73, 0.89, 0.53, 0.012])
        if kind == ARTERY:
            p[4:, 1] -= 1.89
            p[4:, 2] -= 0.71
            p[4:, 0] -= 0.26
        m.tube(p + base, profile * r, kind, sides=32, steps=47, ao=0.78, rough=0.172)
        # Small U-shaped clips with flattened center and rounded end.
        for t in [0.18, 2.83] if kind == DUCT else [0.9]:
            c = base + np.array([t * 0.69, t, t * 0.54])
            if kind == ARTERY:
                c[0] -= 1.1
            size = r + 1.19
            axis = np.array([0.88, -0.44, -0.22])
            back = np.array([0.05, -0.22, 0.97])
            line = [
                c + axis * x * size + back * z * r
                for x, z in (
                    (0.99, -0.21),
                    (0.36, -0.45),
                    (-0.45, -0.46),
                    (-0.95, -0.28),
                    (-1.05, 0.37),
                    (-0.91, 0.93),
                    (-0.44, 1.01),
                    (0.26, 0.96),
                    (0.83, 0.60),
                    (0.99, 0.17),
                )
            ]
            # Rounded rectangular titanium strip, continuously bent across the stump.
            u, v = grid(55, 23)
            center = CubicSpline(np.linspace(0, 1, len(line)), line)(u[:, 0])
            tang = np.gradient(center, axis=0)
            n = np.cross(tang, np.array([0.44, 0.84, 0.21]))
            n /= np.linalg.norm(n, axis=1, keepdims=True)

            def flat(x):
                return np.sign(x) * abs(x) ** 0.51

            clip = (
                center[:, None]
                + 0.22 * n[:, None] * flat(cos(v * pi * 2))[..., None]
                + np.array([0.25, 0.44, 0.115]) * flat(sin(v * pi * 2))[..., None]
            )
            m.surface(clip, xyz(u, v), CLIP, closed=True)
    m.tube(
        [(-53, -50, -12), (-41, -31, -9), (-33, -23, -6), (-32, -16, -10), (-37, -8, -18)],
        [3.5, 3.6, 3.0, 3.2, 3.1],
        DUCT,
        steps=78,
        sides=28,
        ao=0.62,
        rough=0.045,
    )
    # Wisps of fatty serosa overlap the bases. The clipped stumps are not
    # free-standing cylinders and the deeper duct stays mostly obscured.
    t, v = grid(67, 31)
    x = -32.0 + 16.5 * t + 1.27 * v + 0.46 * sin(13 * t + 4 * v)
    y = -26.5 + 9.1 * v + 2.8 * t + 1.01 * sin(8 * t + v) + 0.42 * cos(31 * t - 0.44 * v)
    z = (
        -1.35
        + 2.9 * sin(pi * v)
        + 0.69 * cos(13 * t)
        + 0.28 * sin(32 * t + 2 * v)
        + 0.161 * sin(61 * t - v)
    )
    opacity = (0.74 + 0.20 * sin(29 * t + 2 * v)) * np.clip(np.minimum(t, 1.0 - t) * 6.0, 0.0, 1.0)
    opacity *= np.clip(np.minimum(v, 1.0 - v) * 6.0, 0.0, 1.0)
    film.surface(xyz(x, y, z), xyz(0.37 * t, 0.28 * v), FILM, 0.79, 0.0, opacity)
    for x, y, z, s in [
        (-26.7, -20.7, 0.46, 1.16),
        (-20.2, -20.9, -0.95, 1.52),
        (-16.5, -18.8, -1.64, 1.64),
    ]:
        a, b = grid(26, 19)
        rho = (
            s
            * sin(pi * a) ** 0.67
            * (1.0 + 0.106 * sin(6 * pi * b + 2 * a) + 0.069 * sin(10 * pi * b - 4 * a))
        )
        tuft = xyz(
            x + 1.23 * rho * cos(2 * pi * b) + 1.66 * a,
            y + 1.14 * rho * sin(2 * pi * b) + 2.0 * a,
            z + 3.2 * a - 1.7,
        )
        m.surface(tuft, xyz(a * 0.19, b * 0.14), FAT, 0.72, 0.32, closed=True)
    # A thin, perforated fascial collar covers the transitions from the
    # deeper apron to the crimped ends. Leave the crowns of the clips clear.
    u, v = grid(34, 24)
    for x0, y0, z0, size, tilt in (
        (-24.8, -20.1, 0.08, 2.46, 0.56),
        (-22.5, -17.96, 1.13, 1.83, 0.61),
        (-19.3, -16.81, -0.39, 1.48, 0.73),
    ):
        a = 2.94 * (u - 0.54) + 0.18 * sin(5.7 * v + x0)
        radius = size * (1.04 - 0.42 * v + 0.11 * cos(9 * a + v) + 0.058 * sin(21 * a - v))
        radial = radius * sin(a)
        x = x0 + radial * 0.84 + 2.58 * tilt * v
        y = y0 - radial * 0.47 + 2.24 * v + 0.29 * sin(17 * u - 4.3 * v)
        z = z0 + radius * cos(a) + 0.74 * v + 0.27 * sin(9 * u + 3 * v)
        fade = np.maximum(0.0, sin(pi * u) * sin(pi * v)) ** 0.33
        film.surface(xyz(x, y, z), xyz(x / 17, y / 21), FILM, 0.83, 0.1, 0.92 * fade)


def sac(u, a, lift):
    # Longitudinal profile, noncircular cross sections and two small static traction folds.
    x = -22.0 + 51.0 * u - 3.8 * gauss(u / 0.076) + 5.0 * gauss((1.0 - u) / 0.042)
    r = CubicSpline(
        [0, 0.029, 0.10, 0.18, 0.29, 0.44, 0.60, 0.69, 0.79, 0.88, 0.94, 0.982, 1],
        [0.23, 2.17, 5.77, 7.28, 7.18, 10.44, 13.4, 14.34, 14.1, 12.2, 9.51, 3.06, 0.24],
    )(u)
    s, c = sin(a), cos(a)
    fold = 0.82 * gauss((u - 0.16) / 0.157) + 0.63 * gauss((u - 0.98) / 0.092)
    r *= 1.0 + 0.031 * sin(3 * a + 6 * u) + 0.019 * cos(4 * a - 7 * u) + 0.012 * cos(6 * a + 11 * u)
    r += (
        0.32 * sin(11 * a + 6 * u + 2 * sin(11 * u))
        + 0.183 * sin(16 * a + 22 * u)
        + 0.16 * cos(23 * a - 7 * u)
    ) * fold
    r += 0.17 * sin(21 * u + 2.2 * a) * sin(4 * a - 7 * u) + 0.062 * sin(51 * u + 3 * sin(6 * a)) * cos(
        9 * a + 8 * u
    )
    y = (
        -4.7
        + 14.8 * u
        + 1.34 * sin(7 * u + 0.63)
        + r * s
        + 2.45 * gauss(u / 0.084)
        + 4.65 * gauss((u - 1) / 0.054)
    )
    y -= 1.26 * gauss((u - 0.29) / 0.13) * (0.3 - s)
    z = 1.8 + 5.8 * u + 0.96 * r * c + 0.68 * sin(6 * u - 0.21)
    x -= 2.27 * s * sin(pi * u)
    z += 2.2 * gauss(u / 0.13) + 4.2 * gauss((u - 1) / 0.062)
    z += 0.032 * sin(67 * u + 4 * sin(a * 7)) * cos(13 * a - 4 * u)
    # Neck already mobilised, fundal attachment closer to the bed.
    y += 2.88 * gauss((u - 0.145) / 0.24) + lift * (3.3 + 4.88 * sin(pi * u) + 1.45 * cos(pi * u))
    z += 1.21 * gauss((u - 0.18) / 0.24) + lift * (2.3 + 4.4 * sin(pi * u) + 1.52 * cos(pi * u))
    return xyz(x, y, z)


def gallbladder(m, lift):
    u, v = grid(225, 159)
    a = (v - 0.5) * 2 * pi
    p = sac(u, a, lift)
    ao = np.clip(0.88 + 0.14 * cos(a) + 0.06 * sin(a) + 0.08 * lift, 0.54, 1.04)
    tone = (
        0.15
        + 0.71 * cos(1.49 * pi * u + 0.45)
        - 0.37 * sin(a)
        + 0.16 * cos(3 * a + 6 * u)
        + 0.51 * gauss((u - 0.98) / 0.095)
        + 0.14 * sin(15 * u + 2 * a)
    )
    m.surface(p, xyz(u, v), SAC, ao, tone, closed=True)
