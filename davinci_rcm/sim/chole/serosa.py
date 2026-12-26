"""Material-space folds and small lobules on the mobile anterior serosa."""

from functools import lru_cache
import numpy as np
from .mesh import grid, xyz
from .tissue import NU, NV


@lru_cache(maxsize=1)
def detail():
    u, v = grid(NU, NV)
    a = (v - 0.5) * 2 * np.pi
    s, c = np.sin(a), np.cos(a)
    # Smoothly vary the contour over the visible shoulder. Preserve the
    # measured cuff, the deep face and the fibre attachment corridor.
    window = np.clip(np.minimum(u - 0.123, 0.902 - u) * 11.0, 0.0, 1.0)
    window = window**2 * (3.0 - 2.0 * window) * np.clip((c + 0.25) * 1.9, 0.0, 1.0)
    window *= np.clip((s + 0.98) * 9.0, 0.0, 1.0)
    ridge = 0.41 * np.sin(13 * u + 1.7 * s) + 0.26 * np.cos(20 * u - 3 * a) + 0.21 * np.sin(5 * a + 11 * u)
    ridge -= 0.83 * np.exp(-(((u - 0.413 - 0.028 * s) / 0.06) ** 2) - ((a - 0.45) / 0.69) ** 2)
    ridge += 0.85 * np.exp(-(((u - 0.742 + 0.027 * s) / 0.092) ** 2) - ((a + 0.21) / 0.62) ** 2)
    fat = np.zeros_like(u)
    lobes = np.zeros_like(u)
    rng = np.random.default_rng(6031)
    # The lipid deposits form oblique, interrupted chains, anchored in
    # wall coordinates. Smaller daughter lobules nest against the larger ones.
    for cx, cy, w, h, skew, gain in [
        (0.239, 0.51, 0.066, 0.28, -2.3, 0.95),
        (0.298, 0.19, 0.055, 0.118, -1.6, 0.78),
        (0.331, 0.68, 0.046, 0.21, 2.7, 0.63),
        (0.477, 1.04, 0.136, 0.13, 1.2, 0.73),
        (0.768, -0.66, 0.072, 0.164, 2.9, 0.81),
        (0.827, -0.30, 0.042, 0.20, 3.4, 0.74),
        (0.58, -1.04, 0.101, 0.086, -1.5, 0.58),
        (0.636, 0.34, 0.027, 0.066, 0.6, 0.40),
    ]:
        dx = u - cx
        dy = a - cy - skew * dx + 0.039 * np.sin(63.0 * u + cy)
        radius = (dx / w) ** 2 + (dy / h) ** 2
        mass = np.exp(-1.13 * radius) * gain
        fat += mass
        for _ in range(21):
            tx, ty = rng.normal(0.0, 0.64, 2)
            rx, ry = rng.uniform(0.010, 0.028), rng.uniform(0.025, 0.094)
            d = ((dx - w * tx) / rx) ** 2 + ((dy - h * ty) / ry) ** 2
            lobe = gain * np.exp(-d) * rng.uniform(0.42, 1.04)
            lobes = np.maximum(lobes, lobe)
    lipid = np.clip(window * (0.89 * fat + 0.67 * lobes), 0.0, 1.0)
    relief = (ridge + 0.58 * fat + 0.36 * lobes) * window
    shift = xyz(-0.115 * s * relief, relief * s, relief * c)
    return shift.reshape(-1, 3).astype("f4"), lipid.astype("f4")
