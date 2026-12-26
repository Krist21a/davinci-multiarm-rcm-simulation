"""Scope response over simulation ticks. No dependency on render or observation rate."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter


class ScopeResponse:
    """A sparse incident-light meter and a delayed vapour/condensate model.

    The surface sample estimates a change in illumination, independent of
    output resolution. The per-frame GPU meter still measures the actual
    tissue colour. All amounts here are dimensionless simulation variables.
    """

    def __init__(self):
        self.gain = 1.0
        self.haze = 0.0
        self.film = 0.0
        self.drain = 0.0
        self.reference = None

    def advance(self, skin, eye, forward, fov, active):
        # Smooth centre weighting avoids a discontinuity when tissue crosses
        # the field boundary. A fixed background contribution keeps the meter
        # finite even if the sac leaves the field.
        rays = skin[::113] - eye
        z = rays @ forward
        rr = np.einsum("ij,ij->i", rays, rays)
        radial = np.maximum(rr - z * z, 0.0)
        cone = np.maximum(1.0, np.abs(z) * np.tan(np.deg2rad(fov * 0.5)))
        w = np.exp(-3.6 * radial / (cone * cone)) * (z > 0)
        illumination = float((12.0 + w @ (19600.0 / np.maximum(rr, 3600.0))) / (12.0 + w.sum()))
        if self.reference is None:
            self.reference = illumination
        self.step(illumination / self.reference, active)

    def step(self, light, active):
        # Cooling does not immediately clear moisture on the front element.
        # Only a powered material contact can emit vapour.
        self.haze += (0.115 if active else 0.064) * (float(active) - self.haze)
        if self.haze < 1.0e-5:
            self.haze = 0.0
        self.film += 0.034 * self.haze * (1.0 - self.film) - 0.0115 * self.film
        if self.film < 1.0e-5:
            self.film = 0.0
            self.drain = 0.0
        self.drain = min(0.072, self.drain + 0.00069 * self.film**2)
        target = min(1.19, max(0.78, (max(0.05, light) + 0.12 * self.haze) ** -0.64))
        self.gain += (0.226 if target < self.gain else 0.081) * (target - self.gain)


@lru_cache(maxsize=1)
def glass_map():
    """Meniscus slopes, water height and diffuse veil on the objective."""
    rng = np.random.default_rng(340612)
    h, w = 432, 768
    y, x = np.mgrid[:h, :w].astype("f4")

    def noise(sigma):
        a = gaussian_filter(rng.normal(size=(h, w)).astype("f4"), sigma)
        return a / a.std()

    # Pinned beads collect predominantly near the edge. Keeping this field
    # on the lens also avoids texture swimming when the ECM turns.
    warp = noise(5.1)
    field = np.zeros_like(x)
    X = x + 0.75 * warp
    Y = y + 0.9 * noise(4.3)
    for i in range(114):
        cx, cy = rng.uniform((0.0, 0.0), (w, h))
        radial = ((cx / w - 0.5) * 2.0) ** 2 + ((cy / h - 0.5) * 2.0) ** 2
        if radial < 0.34:
            continue
        r = np.clip(rng.lognormal(1.39, 0.66), 1.1, 21.0)
        rx, ry = r * rng.uniform(0.84, 1.28), r * rng.uniform(1.0, 1.65)
        region = np.s_[
            max(0, int(cy - 2 * ry)) : int(cy + 2 * ry + 1), max(0, int(cx - 2 * rx)) : int(cx + 2 * rx + 1)
        ]
        v = (Y[region] - cy) / ry
        u = (X[region] - cx) / rx - 0.13 * v
        d = u * u + v * v
        cap = np.maximum(0.0, 1.0 - d) ** 1.33 * rng.uniform(0.41, 1.1)
        field[region] = np.maximum(field[region], cap)
    field = gaussian_filter(field, 1.04)
    sy, sx = np.gradient(field)
    edges = ((x / w - 0.5) * 2.0) ** 2 + ((y / h - 0.5) * 1.47) ** 2
    veil = (0.29 + 0.11 * warp + 0.15 * noise(33) + 0.043 * noise(1.5)) * np.clip(edges, 0.12, 1.0)
    return np.stack((sx * 5.1, sy * 5.1, field, np.clip(veil, 0.0, 1.0)), 2).astype("f2")
