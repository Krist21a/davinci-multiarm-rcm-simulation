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
    """A derived optical field. It never feeds back into contact or scoring gates."""

    def __init__(self):
        self.weights, self.cover = insertions()
        self.atlas = np.zeros((*SIZE[::-1], 4), "f4")
        self.atlas[..., 0] = self.cover.reshape(SIZE[::-1])
        self.fraction = 0.0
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
        self.revision += 1
