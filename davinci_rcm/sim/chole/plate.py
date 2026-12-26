"""Project attachment loss onto the liver in its undeformed material chart."""

from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix

from .tissue import template

ORIGIN = (-20, -20)
EXTENT = (44, 24)
RESOLUTION = 6  # samples per mm
SIZE = tuple(a * RESOLUTION for a in EXTENT)


@lru_cache(maxsize=1)
def stroma():
    """Non-periodic material chart in the liver frame, 24 samples/mm.

    Branching capillaries, interrupted fat lobules and two surface slopes.
    The blade exposes this field progressively via the insertion weights.
    """
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(78543)
    scale = 24
    w, h = (n * scale for n in EXTENT)
    y, x = (np.indices((h, w), dtype="f4") + 0.5) / scale
    x += ORIGIN[0]
    y += ORIGIN[1]

    def noise(sigma):
        field = gaussian_filter(rng.standard_normal((h, w), dtype="f4"), sigma)
        return field / field.std()

    # Longitudinally biased lobules and septa, grouped in larger pockets.
    q = np.stack([x + 0.19 * noise(11) + 0.034 * noise(3), 0.72 * y + 0.15 * noise(10)], -1)
    seeds = rng.uniform((-21, -15.5), (25, 4.5), (1190, 2))
    distance, site = cKDTree(seeds).query(q, k=2)
    ridge = np.clip(2.6 * (distance[..., 1] - distance[..., 0]), 0, 1)
    height = 1.0 - np.minimum(1.0, distance[..., 0] / 0.86)**2
    patch = 0.31 * noise(31) + 0.19 * np.sin(0.55 * x - 0.68 * y) + 0.067 * noise(5)
    fat = height * (0.14 + 0.86 * np.sqrt(ridge)) * np.clip(0.62 + patch, 0, 1)
    fat *= rng.uniform(0.45, 1.0, len(seeds))[site[..., 0]]
    fat = gaussian_filter(fat, 1.18).astype("f4")

    # Branches originate on the actual bed insertions, taper away from them
    # and split off smaller meandering tributaries into adjacent lobules.
    vessels = np.zeros_like(x)

    def twig(start, theta, length, width, level):
        samples = max(8, int(length * 2.6 * scale))
        u = np.linspace(0, 1, samples)
        angle = theta + 0.31 * np.sin(9 * u + rng.uniform(0, 6.28))
        angle += 0.23 * np.sin(24 * u + rng.uniform(0, 6.28)) + 0.042 * rng.standard_normal(samples)
        step = np.column_stack((np.sin(angle), np.cos(angle))) * (length / samples)
        path = start + np.cumsum(step, axis=0)
        ix, iy = ((path - ORIGIN) * scale).astype(int).T
        valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        np.maximum.at(vessels, (iy[valid], ix[valid]), (width * (1.0 - 0.77 * u))[valid])
        if level:
            for side, t in ((1, rng.uniform(0.20, 0.42)), (-1, rng.uniform(0.54, 0.81))):
                j = int(t * samples)
                twig(path[j], angle[j] + side * rng.uniform(0.43, 1.18),
                     length * rng.uniform(0.38, 0.71), width * 0.69, level - 1)

    roots = template()["bottom"]
    for p in roots[::37, :2]:
        theta = rng.uniform(-0.74, 0.74)
        twig(p, theta, rng.uniform(3.8, 8.2), rng.uniform(0.76, 1.45), 3)
        twig(p, np.pi + theta, rng.uniform(1.7, 3.5), 0.84, 2)
    vessel = 2.72 * gaussian_filter(vessels, 1.12) + 2.11 * gaussian_filter(vessels, 3.42)
    vessel = np.clip(vessel * (1.0 - 0.64 * fat), 0, 1)
    relief = fat * 0.185 + vessel * 0.034 + noise(3.0) * 0.006
    dy, dx = np.gradient(relief, 1.0 / scale)
    atlas = np.stack([vessel, fat, 0.5 - 0.58 * dx, 0.5 - 0.58 * dy], -1)
    return np.rint(255.0 * np.clip(atlas, 0, 1)).astype("u1")


@lru_cache(maxsize=1)
def recession():
    # Downsample once onto the same 0.5 mm grid as contact, fluid and RGB.
    micro = stroma()[..., 1].astype("f4") / 255.0
    cells = micro.reshape(2 * EXTENT[1], 12, 2 * EXTENT[0], 12).mean((1, 3))
    return 0.26 - 0.42 * cells


@lru_cache(maxsize=1)
def insertions():
    """Overlapping tapered fans. Each column belongs to one load-bearing fibre."""
    d = template()
    x, y = d["bottom"][:, :2].T
    span = d["top"] - d["bottom"]
    rng = np.random.default_rng(421372)
    # Work on a bounded rectangle per root, then discard its empty corners.
    sy, sx = np.mgrid[-19:55, -26:27].reshape(2, 1, -1).astype("i4")
    ix = np.floor((x[:, None] - ORIGIN[0]) * RESOLUTION).astype("i4") + sx
    iy = np.floor((y[:, None] - ORIGIN[1]) * RESOLUTION).astype("i4") + sy
    dx = (ix.astype("f4") + 0.5) / RESOLUTION + ORIGIN[0] - x[:, None]
    dy = (iy.astype("f4") + 0.5) / RESOLUTION + ORIGIN[1] - y[:, None]
    phase = 0.49 * x + rng.normal(0.0, 0.36, len(x)).astype("f4")
    lean = np.clip(span[:, 0] / np.maximum(1.0, span[:, 1]), -0.46, 0.46)
    reach = 3.25 + 0.32 * span[:, 1] + 0.85 * np.sin(phase) + rng.uniform(-0.7, 0.7, len(x)).astype("f4")
    long = dy / np.where(dy > 0, reach[:, None], 2.38 + 0.61 * np.cos(phase[:, None]))
    across = dx - 0.65 * lean[:, None] * dy - 0.23 * np.sin(1.1 * dy + phase[:, None])
    across /= rng.uniform(0.47, 1.12, (len(x), 1)) * (1.0 + 0.25 * np.abs(long))
    weight = 1.0 - across**2 - long**2
    valid = (weight > 0) & (ix >= 0) & (ix < SIZE[0]) & (iy >= 0) & (iy < SIZE[1])
    row, col = np.nonzero(valid)
    pixels = (iy[row, col] * SIZE[0] + ix[row, col]).astype("i4")
    w = weight[row, col] ** 2
    density = np.bincount(pixels, w, minlength=SIZE[0] * SIZE[1])
    shape = (len(density), len(x))
    matrix = csr_matrix(((w / density[pixels]).astype("f4"), (pixels, row)), shape=shape)
    coverage = -np.expm1(-0.22 * density)
    return matrix, coverage.astype("f4")


class Plate:
    """Exposure and bed recession derived from irreversible attachment loss."""

    def __init__(self):
        self.weights, self.cover = insertions()
        self.relief = recession()
        self.atlas = np.zeros((*SIZE[::-1], 4), "f4")
        self.atlas[..., 0] = self.cover.reshape(SIZE[::-1])
        self.fraction = 0.0
        self.sink = np.zeros((161, 161), "f4")
        self.revision = 0

    def advance(self, status, scorched):
        # Derive from the complete monotonic mask. Exact at reset and independent
        # of packet size, order of rupture, and number of frames rendered.
        for i, mask in enumerate((status != 0, status == 2, scorched), 1):
            if mask.any():
                field = self.weights @ mask.astype("f4")
                self.atlas[..., i] = np.minimum(field, 1.0).reshape(SIZE[::-1])
            else:
                self.atlas[..., i] = 0.0
        self.fraction = (
            1.0 if status.all() else float(np.average(self.atlas[..., 1].ravel(), weights=self.cover))
        )
        # Interpolate cell-centred measurements onto grid nodes. The next
        # committed step uses the same relief for contact and wet appearance.
        root = self.atlas[1::3, 1::3]
        drop = root[..., 0] * (root[..., 1] * self.relief + 0.09 * root[..., 2])
        x, y = (80 + 2 * v for v in ORIGIN)
        patch = self.sink[x:x + drop.shape[1] + 1, y:y + drop.shape[0] + 1]
        patch.fill(0)
        for i in (0, 1):
            for j in (0, 1):
                patch[i:i + drop.shape[1], j:j + drop.shape[0]] += 0.25 * drop.T
        self.revision += 1
